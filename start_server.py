"""
Simple startup script for the Semantic CSV AI Agent
"""

import uvicorn
import os

if __name__ == "__main__":
    print("🚀 Starting Semantic CSV AI Agent Server...")
    print("🌐 Web interface will be available at: http://localhost:8001")
    print("📖 API docs will be available at: http://localhost:8001/docs")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 60)
    
    # Start the server
    uvicorn.run(
        "app:app",
        host="0.0.0.0", 
        port=8001, 
        reload=False,
        log_level="info"
    )