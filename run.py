"""
SentiScope - Application Runner
Start the API server or dashboard from a single entry point.
"""

import sys
import subprocess


def run_api():
    """Start the FastAPI server."""
    import uvicorn
    from config.settings import get_settings

    settings = get_settings()
    print(f"\n🚀 Starting {settings.APP_NAME} API Server")
    print(f"📡 Docs: http://localhost:{settings.API_PORT}/docs")
    print(f"📡 ReDoc: http://localhost:{settings.API_PORT}/redoc\n")

    uvicorn.run(
        "src.api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level="info"
    )


def run_dashboard():
    """Start the Streamlit dashboard."""
    from config.settings import get_settings

    settings = get_settings()
    print(f"\n🎨 Starting {settings.APP_NAME} Dashboard")
    print(f"🌐 Open: http://localhost:{settings.STREAMLIT_PORT}\n")

    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "dashboard/app.py",
        "--server.port", str(settings.STREAMLIT_PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ])


def run_both():
    """Start both API and Dashboard concurrently."""
    import threading

    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()

    print("\n⏳ Starting dashboard in 3 seconds...")
    import time
    time.sleep(3)

    run_dashboard()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = sys.argv[1].lower()
        if cmd == "api":
            run_api()
        elif cmd == "dashboard":
            run_dashboard()
        elif cmd == "both":
            run_both()
        else:
            print("Usage: python run.py [api|dashboard|both]")
    else:
        # Default: start dashboard (most impressive for demos)
        print("Usage: python run.py [api|dashboard|both]")
        print("\nStarting dashboard by default...")
        run_dashboard()
