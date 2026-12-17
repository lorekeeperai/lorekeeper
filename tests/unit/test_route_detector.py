"""Tests for route detection."""

import pytest
from lorekeeper.cross_repo.route_detector import RouteDetector


def test_flask_route_detection():
    """Test Flask route detection."""
    source = """
from flask import Flask
app = Flask(__name__)

@app.route('/api/users', methods=['GET', 'POST'])
def get_users():
    return {'users': []}

@app.route('/api/users/<user_id>')
def get_user(user_id):
    return {'id': user_id}
"""
    detector = RouteDetector()
    routes = detector.detect_routes_in_file(
        "app.py", "service1", source, "python"
    )

    assert len(routes) >= 2

    # Check first route
    users_routes = [r for r in routes if '/api/users' in r.path and r.path == '/api/users']
    assert len(users_routes) == 2  # GET and POST
    methods = {r.method for r in users_routes}
    assert 'GET' in methods
    assert 'POST' in methods

    # Check second route
    user_route = [r for r in routes if '<user_id>' in r.path or 'user_id' in r.path]
    assert len(user_route) >= 1


def test_fastapi_route_detection():
    """Test FastAPI route detection."""
    source = """
from fastapi import FastAPI
app = FastAPI()

@app.get('/api/items')
async def list_items():
    return []

@app.post('/api/items')
async def create_item(item: dict):
    return item
"""
    detector = RouteDetector()
    routes = detector.detect_routes_in_file(
        "main.py", "service1", source, "python"
    )

    assert len(routes) == 2

    get_route = [r for r in routes if r.method == 'GET'][0]
    assert get_route.path == '/api/items'
    assert get_route.framework == 'fastapi'

    post_route = [r for r in routes if r.method == 'POST'][0]
    assert post_route.path == '/api/items'


def test_express_route_detection():
    """Test Express.js route detection."""
    source = """
const express = require('express');
const app = express();

app.get('/api/users', getUsers);
app.post('/api/users', createUser);

function getUsers(req, res) {
    res.json([]);
}
"""
    detector = RouteDetector()
    routes = detector.detect_routes_in_file(
        "server.js", "service1", source, "javascript"
    )

    assert len(routes) == 2

    methods = {r.method for r in routes}
    assert 'GET' in methods
    assert 'POST' in methods

    paths = {r.path for r in routes}
    assert '/api/users' in paths


def test_spring_route_detection():
    """Test Spring @RequestMapping detection."""
    source = """
package com.example.api;

import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api")
public class UserController {

    @GetMapping("/users")
    public List<User> getUsers() {
        return userService.findAll();
    }

    @PostMapping("/users")
    public User createUser(@RequestBody User user) {
        return userService.save(user);
    }
}
"""
    detector = RouteDetector()
    routes = detector.detect_routes_in_file(
        "UserController.java", "service1", source, "java"
    )

    assert len(routes) >= 2

    get_route = [r for r in routes if r.method == 'GET']
    assert len(get_route) >= 1
    assert '/users' in get_route[0].path

    post_route = [r for r in routes if r.method == 'POST']
    assert len(post_route) >= 1


def test_route_with_parameters():
    """Test route parameter detection."""
    source = """
@app.route('/api/users/{user_id}/posts/{post_id}')
def get_user_post(user_id, post_id):
    return {}
"""
    detector = RouteDetector()
    routes = detector.detect_routes_in_file(
        "app.py", "service1", source, "python"
    )

    assert len(routes) >= 1
    assert '{user_id}' in routes[0].path
    assert '{post_id}' in routes[0].path


def test_empty_file():
    """Test handling of empty file."""
    detector = RouteDetector()
    routes = detector.detect_routes_in_file(
        "empty.py", "service1", "", "python"
    )

    assert len(routes) == 0


def test_unsupported_language():
    """Test handling of unsupported language."""
    detector = RouteDetector()
    routes = detector.detect_routes_in_file(
        "test.rb", "service1", "# Ruby code", "ruby"
    )

    assert len(routes) == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
