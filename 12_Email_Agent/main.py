import os
import sys
import uvicorn

# Ensure the current directory is in the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

if __name__ == "__main__":
    print("Starting FastAPI server via main.py...")
    # Runs the app defined in app/api.py
    uvicorn.run("app.api:app", host="127.0.0.1", port=8000, reload=True)
