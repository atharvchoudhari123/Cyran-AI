# Cyran Architecture

Browser
    |
    v
Cyran API
    |
    v
Cyran Engine
    |
    +-- Model Registry
    |
    +-- Memory
    |
    +-- Context
    |
    +-- File handling
    |
    v
Cyran Runtime
    |
    v
Cyran Model

The runtime is deliberately separated from the API so the model
implementation can change without rewriting the frontend.
