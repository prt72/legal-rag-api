#!/bin/bash
# Download data if it doesn't exist
echo "Downloading data..."
python download_data.py

# Ingest data to build the database
echo "Building database..."
python ingest.py

# Start the FastAPI server on port 10000 (Render's default)
echo "Starting server..."
uvicorn main:app --host 0.0.0.0 --port 10000