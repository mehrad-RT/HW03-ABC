# MLOps Pipeline: Encoder Embedding & Semantic Search

A complete, end-to-end MLOps pipeline for deploying a HuggingFace sentence-transformer (`all-MiniLM-L6-v2`) as a scalable, production-ready semantic search API. This project demonstrates model packaging, containerization, and advanced Kubernetes deployment strategies.

## Architecture & Stages

### **Phase A: Model Bundle & Registry (HW3_A)**
- Downloads and freezes the `all-MiniLM-L6-v2` model into a standalone bundle.
- Implements a custom 7-step PyTorch inference pipeline (Mean-pooling + L2 Normalization).
- Generates SHA-256 manifests for integrity verification.
- Registers artifacts in **MLflow** and uploads the bundle to **MinIO** (S3).

### **Phase B: API & Containerization (HW3_B)**
- Wraps the bundle in a **FastAPI** service with 6 endpoints (`/embed`, `/search`, `/health`, etc.).
- Implements strict Pydantic schemas (`extra="forbid"`) as a leakage firewall.
- Connects to **Qdrant** (Vector DB) and **PostgreSQL** for hybrid semantic search.
- Dockerized using a multi-stage build (CPU-only PyTorch, non-root user, **< 2GB image size**).
- Fully tested with `pytest` (15 test cases).

### **Phase C: Kubernetes Production Deployment (HW3_C)**
Deployed to a `k3s` cluster demonstrating 7 critical MLOps production scenarios:
1. **First Deployment:** Init containers, Startup/Liveness/Readiness probes, and resource quotas.
2. **Failure Modes:** `OOMKilled` demonstration and self-healing with 0 downtime.
3. **Rolling Updates:** Zero-downtime deployments and ConfigMap hot-reloading.
4. **Blue/Green Deployment:** Atomic traffic cutover using Service selectors.
5. **Autoscaling (HPA):** CPU-based Horizontal Pod Autoscaling (1 → 3 → 1 replicas).
6. **High Availability (PDB):** PodDisruptionBudgets to prevent node-drain outages.
7. **Graceful Shutdown:** `preStop` hooks for connection draining and scale-to-zero.

## Tech Stack
- **ML/AI:** PyTorch, HuggingFace Transformers
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Infrastructure:** Docker, Kubernetes (k3s)
- **Datastores:** Qdrant (Vector), PostgreSQL (Relational), MinIO (Object Storage)
- **MLOps:** MLflow, Pytest

