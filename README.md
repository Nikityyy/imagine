# Imagine

Imagine is a local-first infinite image feed inspired by Grok Imagine. It is focused on one job: generate images continuously, let you scroll forever, and keep liked images permanently.

## Features

- Local image generation with `stabilityai/sdxl-turbo`
- Infinite feed that generates one new image at a time
- Prompt mode for steering the stream
- Persistent likes stored on disk and in SQLite
- Fallback procedural generator for UI/dev work if the model is unavailable

## Stack

- Frontend: React + Vite
- Backend: FastAPI
- Model runtime: Diffusers + PyTorch

## Requirements

- Node.js 22+
- Python 3.12+
- NVIDIA GPU recommended for real local generation

## Quick Start

1. Install root dependencies:

```bash
npm install
```

2. Install frontend dependencies:

```bash
cd frontend
npm install
cd ..
```

3. Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

4. Run the app:

```bash
npm run dev
```

- Frontend: `http://localhost:5173`
- API: `http://localhost:8000`

## Environment

Optional environment variables:

```bash
set IMAGINE_MODEL_ID=stabilityai/sdxl-turbo
set IMAGINE_FORCE_PROCEDURAL=1
```

- `IMAGINE_MODEL_ID`: override the default diffusers model
- `IMAGINE_FORCE_PROCEDURAL=1`: skip model loading and use the fallback generator

## Repository Notes

- Generated images, local likes, and SQLite data in `backend/data/` are ignored by git
- Build artifacts and `node_modules/` are ignored by git
- This repo is intended to be committed from the project root

## Known Behavior

- The first real model load can take time because Diffusers may download model files
- If local model loading fails, the API exposes fallback status through `/api/health`
