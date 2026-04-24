"""
PsyFi - AI-Powered Behavioral Finance Coach
Main Application Entry Point
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
import sys

from app.config import settings
from app.database import engine, Base
from app.api.v1.predict import router as predict_router
from app.api.v1.portal import router as portal_router

# Configure logging
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    level=settings.LOG_LEVEL
)
logger.add(
    settings.LOG_FILE_PATH,
    rotation=settings.LOG_ROTATION,
    retention=settings.LOG_RETENTION,
    level=settings.LOG_LEVEL
)

# Create database tables
Base.metadata.create_all(bind=engine)

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-Powered Behavioral Finance Coach - ML-driven spending analysis and personalized financial guidance",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static assets and demo frontend.
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
async def startup_event():
    """Application startup tasks"""
    logger.info(f"🚀 Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"📊 Database: {settings.DATABASE_URL}")
    logger.info(f"🤖 ML Models path: {settings.MODEL_PATH}")
    logger.info(f"Debug mode: {settings.DEBUG_MODE}")


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown tasks"""
    logger.info(f"👋 Shutting down {settings.APP_NAME}")


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - Health check"""
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "healthy",
        "message": "PsyFi API is running! Visit /docs for interactive API documentation."
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check endpoint"""
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "debug": settings.DEBUG_MODE
    }


@app.get("/demo", include_in_schema=False)
async def demo_page():
    """Serve demo portal page."""
    demo_file = STATIC_DIR / "index.html"
    if not demo_file.exists():
        return JSONResponse(status_code=404, content={"error": "Demo page not found"})
    return FileResponse(demo_file)


@app.get("/demo/portal", include_in_schema=False)
async def demo_portal_page():
    """Serve demo portal page (explicit route)."""
    demo_file = STATIC_DIR / "index.html"
    if not demo_file.exists():
        return JSONResponse(status_code=404, content={"error": "Demo page not found"})
    return FileResponse(demo_file)


@app.get("/demo/login", include_in_schema=False)
async def demo_login_page():
    """Serve standalone login page."""
    demo_file = STATIC_DIR / "login.html"
    if not demo_file.exists():
        return JSONResponse(status_code=404, content={"error": "Login page not found"})
    return FileResponse(demo_file)


@app.get("/demo/signup", include_in_schema=False)
async def demo_signup_page():
    """Serve standalone sign-up page."""
    demo_file = STATIC_DIR / "signup.html"
    if not demo_file.exists():
        return JSONResponse(status_code=404, content={"error": "Signup page not found"})
    return FileResponse(demo_file)


# API routers
app.include_router(predict_router)
app.include_router(portal_router)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG_MODE else "An unexpected error occurred"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD
    )
