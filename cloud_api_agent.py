"""
Cloud API version of the Intelligent CSV Agent
Uses the same logic as csv_ai_agent.py but serves it via FastAPI
"""

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import Dict
import pandas as pd
import re
from difflib import SequenceMatcher
import uvicorn
import io
from gtts import gTTS
import speech_recognition as sr
from pydub import AudioSegment

# Import the intelligent agent logic
from csv_ai_agent import GoogleSheetsIntelligentAgent

app = FastAPI(
    title="Intelligent Google Sheets AI Agent API",
    description="AI agent that understands natural language questions and searches Google Sheets data dynamically",
    version="1.0.0"
)

# Mount static files and templates
import logging
logger = logging.getLogger(__name__)

try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
    templates = Jinja2Templates(directory="templates")
    logger.info("Jinja2Templates and static files mounted successfully.")
except Exception as e:
    templates = None
    logger.error(f"Error mounting static files or Jinja2Templates: {e}")

# Initialize the AI agent
# NOTE: The Google Sheet ID and worksheet names need to be provided by the user.
# For now, we'll initialize with None and default worksheet names.
# The user will be prompted for these details.
agent = GoogleSheetsIntelligentAgent(
    google_sheet_id=os.getenv('GOOGLE_SHEET_ID'),
    trainer_worksheet_name=os.getenv('TRAINER_WORKSHEET_NAME', 'trainer_details'),
    session_worksheet_name=os.getenv('SESSION_WORKSHEET_NAME', 'trainer_session_details')
)

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main HTML page"""
    if templates:
        return templates.TemplateResponse("index.html", {"request": {}})
    else:
        return HTMLResponse("""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>🤖 Intelligent CSV AI Agent</title>
            <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
            <style>
                * { margin: 0; padding: 0; box-sizing: border-box; }
                
                body {
                    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh;
                    padding: 20px;
                }
                
                .container {
                    max-width: 1000px;
                    margin: 0 auto;
                    background: rgba(255, 255, 255, 0.95);
                    backdrop-filter: blur(20px);
                    border-radius: 20px;
                    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
                    overflow: hidden;
                }
                
                .header {
                    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
                    color: white;
                    padding: 30px;
                    text-align: center;
                }
                
                .header h1 {
                    font-size: 2.5rem;
                    margin-bottom: 10px;
                    font-weight: 700;
                }
                
                .header p {
                    font-size: 1.1rem;
                    opacity: 0.9;
                }
                
                .feature-badges {
                    margin-top: 15px;
                }
                
                .badge {
                    display: inline-block;
                    background: rgba(255, 255, 255, 0.2);
                    padding: 8px 16px;
                    border-radius: 20px;
                    margin: 5px;
                    font-size: 0.9rem;
                    font-weight: 600;
                }
                
                .main-content {
                    padding: 30px;
                }
                
                .example-section {
                    margin-bottom: 30px;
                }
                
                .example-section h3 {
                    color: #1e293b;
                    margin-bottom: 20px;
                    font-size: 1.3rem;
                    display: flex;
                    align-items: center;
                    gap: 10px;
                }
                
                .example-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 15px;
                }
                
                .example-card {
                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    color: white;
                    border: none;
                    padding: 20px;
                    border-radius: 15px;
                    cursor: pointer;
                    font-weight: 600;
                    transition: all 0.3s ease;
                    text-align: left;
                }
                
                .example-card:hover {
                    transform: translateY(-5px);
                    box-shadow: 0 10px 20px rgba(240, 147, 251, 0.3);
                }
                
                .example-card i {
                    font-size: 1.5rem;
                    margin-bottom: 10px;
                    display: block;
                }
                
                .chat-container {
                    background: #f8fafc;
                    border: 2px solid #e2e8f0;
                    border-radius: 15px;
                    height: 450px;
                    overflow-y: auto;
                    padding: 25px;
                    margin-bottom: 20px;
                    scroll-behavior: smooth;
                }
                
                .message {
                    margin: 20px 0;
                    animation: slideIn 0.5s ease;
                }
                
                @keyframes slideIn {
                    from { opacity: 0; transform: translateX(-20px); }
                    to { opacity: 1; transform: translateX(0); }
                }
                
                .user-message {
                    text-align: right;
                }
                
                .user-bubble {
                    display: inline-block;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 15px 20px;
                    border-radius: 20px 20px 5px 20px;
                    max-width: 70%;
                    box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
                }
                
                .bot-message {
                    text-align: left;
                }
                
                .bot-bubble {
                    display: inline-block;
                    background: white;
                    color: #1e293b;
                    padding: 15px 20px;
                    border-radius: 20px 20px 20px 5px;
                    max-width: 90%;
                    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
                    border: 1px solid #e2e8f0;
                }
                
                /* Table Styles */
                .query-header {
                    font-size: 1.1rem;
                    font-weight: 600;
                    color: #1e293b;
                    margin-bottom: 20px;
                    padding: 10px;
                    background: #f1f5f9;
                    border-radius: 8px;
                }
                
                .results-section {
                    margin: 20px 0;
                }
                
                .section-title {
                    font-size: 1.1rem;
                    font-weight: 600;
                    color: #1e293b;
                    margin-bottom: 15px;
                    display: flex;
                    align-items: center;
                    gap: 8px;
                }
                
                .table-container {
                    overflow-x: auto;
                    border-radius: 8px;
                    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
                }
                
                .results-table {
                    width: 100%;
                    border-collapse: collapse;
                    background: white;
                    font-size: 0.9rem;
                }
                
                .results-table th {
                    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
                    color: white;
                    padding: 12px 8px;
                    text-align: left;
                    font-weight: 600;
                    font-size: 0.85rem;
                }
                
                .results-table td {
                    padding: 10px 8px;
                    border-bottom: 1px solid #e2e8f0;
                    vertical-align: top;
                }
                
                .results-table tr:hover {
                    background-color: #f8fafc;
                }
                
                .trainer-name {
                    font-weight: 600;
                    color: #1e293b;
                }
                
                .domain {
                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    color: white;
                    padding: 4px 8px;
                    border-radius: 12px;
                    font-size: 0.8rem;
                    font-weight: 500;
                    text-align: center;
                }
                
                .experience {
                    color: #6366f1;
                    font-weight: 500;
                }
                
                .rate {
                    color: #dc2626;
                    font-weight: 600;
                }
                
                .mode {
                    padding: 4px 8px;
                    border-radius: 12px;
                    font-size: 0.8rem;
                    font-weight: 500;
                    text-align: center;
                    background: #dbeafe;
                    color: #1d4ed8;
                }
                
                .rating {
                    color: #f59e0b;
                    font-weight: 600;
                }
                
                .topic {
                    font-weight: 500;
                    color: #1e293b;
                }
                
                .location {
                    color: #6b7280;
                    font-style: italic;
                }
                
                .summary {
                    margin-top: 15px;
                    padding: 10px;
                    background: #f0f9ff;
                    border-left: 4px solid #0ea5e9;
                    border-radius: 4px;
                    font-style: italic;
                    color: #0c4a6e;
                }
                
                .no-results {
                    padding: 20px;
                    background: #fef2f2;
                    border: 1px solid #fecaca;
                    border-radius: 8px;
                    color: #dc2626;
                    text-align: center;
                }
                
                .help-message {
                    padding: 20px;
                    background: #f0f9ff;
                    border-radius: 8px;
                    border: 1px solid #bae6fd;
                }
                
                .help-message ul {
                    margin: 10px 0;
                    padding-left: 20px;
                }
                
                .help-message li {
                    margin: 5px 0;
                    color: #0c4a6e;
                }
                
                .input-section {
                    background: white;
                    padding: 25px;
                    border-radius: 15px;
                    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
                }
                
                .input-container {
                    display: flex;
                    gap: 15px;
                    align-items: center;
                }
                
                .question-input {
                    flex: 1;
                    padding: 15px 20px;
                    border: 2px solid #e2e8f0;
                    border-radius: 25px;
                    font-size: 16px;
                    outline: none;
                    transition: border-color 0.3s ease;
                }
                
                .question-input:focus {
                    border-color: #11998e;
                    box-shadow: 0 0 0 3px rgba(17, 153, 142, 0.1);
                }
                
                .action-btn {
                    padding: 15px 25px;
                    border: none;
                    border-radius: 25px;
                    font-weight: 600;
                    cursor: pointer;
                    transition: all 0.3s ease;
                    font-size: 14px;
                }
                
                .send-btn {
                    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
                    color: white;
                }
                
                .send-btn:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 8px 15px rgba(17, 153, 142, 0.3);
                }
                
                .voice-btn {
                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    color: white;
                }
                
                .voice-btn:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 8px 15px rgba(240, 147, 251, 0.3);
                }
                
                .loading {
                    display: none;
                    text-align: center;
                    padding: 20px;
                    color: #11998e;
                    font-weight: 500;
                }
                
                .loading i {
                    animation: pulse 1.5s ease-in-out infinite;
                    margin-right: 10px;
                }
                
                @keyframes pulse {
                    0%, 100% { opacity: 1; }
                    50% { opacity: 0.5; }
                }
                
                .stats-bar {
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 15px 30px;
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    font-size: 0.9rem;
                }
                
                .stat-item {
                    display: flex;
                    align-items: center;
                    gap: 8px;
                }
                
                @media (max-width: 768px) {
                    .container { margin: 10px; border-radius: 15px; }
                    .header h1 { font-size: 2rem; }
                    .main-content { padding: 20px; }
                    .input-container { flex-direction: column; }
                    .question-input { width: 100%; margin-bottom: 10px; }
                    .example-grid { grid-template-columns: 1fr; }
                    .stats-bar { flex-direction: column; gap: 10px; }
                }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1><i class="fas fa-robot"></i> Intelligent CSV AI Agent</h1>
                    <p>Dynamic AI-powered data analysis without hardcoded rules</p>
                    <div class="feature-badges">
                        <span class="badge"><i class="fas fa-brain"></i> Smart Understanding</span>
                        <span class="badge"><i class="fas fa-search"></i> Semantic Search</span>
                        <span class="badge"><i class="fas fa-magic"></i> No If-Else Logic</span>
                    </div>
                </div>
                
                <div class="stats-bar">
                    <div class="stat-item">
                        <i class="fas fa-database"></i>
                        <span>CSV Data Loaded</span>
                    </div>
                    <div class="stat-item">
                        <i class="fas fa-cogs"></i>
                        <span>Dynamic Processing</span>
                    </div>
                    <div class="stat-item">
                        <i class="fas fa-language"></i>
                        <span>Natural Language</span>
                    </div>
                </div>
                
                <div class="main-content">
                    <div class="example-section">
                        <h3><i class="fas fa-lightbulb"></i> Try these intelligent questions:</h3>
                        <div class="example-grid">
                            <button class="example-card" onclick="askQuestion('Who can teach blockchain technology?')">
                                <i class="fab fa-bitcoin"></i>
                                <div>Blockchain Experts</div>
                                <small>Find blockchain trainers</small>
                            </button>
                            <button class="example-card" onclick="askQuestion('Show me experienced DevOps trainers')">
                                <i class="fas fa-cogs"></i>
                                <div>DevOps Specialists</div>
                                <small>Experienced DevOps trainers</small>
                            </button>
                            <button class="example-card" onclick="askQuestion('Which trainer is most experienced in AI?')">
                                <i class="fas fa-brain"></i>
                                <div>AI Experts</div>
                                <small>Most experienced AI trainers</small>
                            </button>
                            <button class="example-card" onclick="askQuestion('What is the cost for cloud training?')">
                                <i class="fas fa-cloud"></i>
                                <div>Cloud Training Cost</div>
                                <small>Pricing information</small>
                            </button>
                            <button class="example-card" onclick="askQuestion('List all trainers with their domains')">
                                <i class="fas fa-list"></i>
                                <div>All Trainers</div>
                                <small>Complete trainer list</small>
                            </button>
                            <button class="example-card" onclick="askQuestion('Who teaches Python programming?')">
                                <i class="fab fa-python"></i>
                                <div>Python Trainers</div>
                                <small>Python programming experts</small>
                            </button>
                        </div>
                    </div>
                    
                    <div class="chat-container" id="chatContainer">
                        <div class="message bot-message">
                            <div class="bot-bubble">
                                <strong><i class="fas fa-robot"></i> AI Agent:</strong> 
                                Hello! I'm your intelligent CSV assistant. I can understand natural language questions 
                                and dynamically analyze your trainer data without any hardcoded rules. Ask me anything! 🚀
                            </div>
                        </div>
                    </div>
                    
                    <div class="loading" id="loading">
                        <i class="fas fa-brain"></i> AI is processing your question intelligently...
                    </div>
                    
                    <div class="input-section">
                        <div class="input-container">
                            <input type="text" 
                                   class="question-input" 
                                   id="questionInput" 
                                   placeholder="Ask me anything about trainers and sessions..." 
                                   onkeypress="handleKeyPress(event)">
                            <button class="action-btn send-btn" onclick="sendQuestion()">
                                <i class="fas fa-paper-plane"></i> Send
                            </button>
                            <button class="action-btn voice-btn" onclick="startVoiceInput()" id="voiceBtn">
                                <i class="fas fa-microphone"></i> Voice
                            </button>
                        </div>
                    </div>
                </div>
            </div>
            
            <script>
                function addMessage(message, isUser = false) {
                    const container = document.getElementById('chatContainer');
                    const messageDiv = document.createElement('div');
                    messageDiv.className = 'message ' + (isUser ? 'user-message' : 'bot-message');
                    
                    const bubble = document.createElement('div');
                    bubble.className = isUser ? 'user-bubble' : 'bot-bubble';
                    
                    if (isUser) {
                        bubble.innerHTML = '<strong><i class="fas fa-user"></i> You:</strong> ' + message;
                    } else {
                        // Check if message contains HTML (tables)
                        if (message.includes('<table') || message.includes('<div class=')) {
                            bubble.innerHTML = '<strong><i class="fas fa-robot"></i> AI Agent:</strong><br><br>' + message;
                        } else {
                            bubble.innerHTML = '<strong><i class="fas fa-robot"></i> AI Agent:</strong> ' + 
                                message.replace(/\\n/g, '<br>')
                                      .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
                                      .replace(/🧑‍🏫/g, '<i class="fas fa-chalkboard-teacher"></i>')
                                      .replace(/📅/g, '<i class="fas fa-calendar-alt"></i>')
                                      .replace(/💡/g, '<i class="fas fa-lightbulb"></i>');
                        }
                    }
                    
                    messageDiv.appendChild(bubble);
                    container.appendChild(messageDiv);
                    container.scrollTop = container.scrollHeight;
                }
                
                function askQuestion(question) {
                    document.getElementById('questionInput').value = question;
                    sendQuestion();
                }
                
                function handleKeyPress(event) {
                    if (event.key === 'Enter') {
                        sendQuestion();
                    }
                }
                
                async function sendQuestion() {
                    const input = document.getElementById('questionInput');
                    const question = input.value.trim();
                    
                    if (!question) return;
                    
                    addMessage(question, true);
                    input.value = '';
                    
                    // Show loading
                    document.getElementById('loading').style.display = 'block';
                    
                    try {
                        const response = await fetch('/ask', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ question: question })
                        });
                        
                        const data = await response.json();
                        addMessage(data.answer);
                    } catch (error) {
                        addMessage('Sorry, there was an error processing your question: ' + error.message);
                    } finally {
                        document.getElementById('loading').style.display = 'none';
                    }
                }
                
                function startVoiceInput() {
                    if ('webkitSpeechRecognition' in window) {
                        const recognition = new webkitSpeechRecognition();
                        recognition.continuous = false;
                        recognition.interimResults = false;
                        recognition.lang = 'en-US';
                        
                        recognition.onstart = function() {
                            document.getElementById('voiceBtn').innerHTML = '<i class="fas fa-circle" style="color: red;"></i> Listening...';
                        };
                        
                        recognition.onresult = function(event) {
                            const transcript = event.results[0][0].transcript;
                            document.getElementById('questionInput').value = transcript;
                            sendQuestion();
                        };
                        
                        recognition.onend = function() {
                            document.getElementById('voiceBtn').innerHTML = '<i class="fas fa-microphone"></i> Voice';
                        };
                        
                        recognition.start();
                    } else {
                        alert('Voice recognition not supported in this browser');
                    }
                }
            </script>
        </body>
        </html>
        """)

@app.post("/ask")
async def ask_question(request: Dict[str, str]):
    """
    Main endpoint to answer questions
    """
    question = request.get("question", "").strip()
    
    if not question:
        raise HTTPException(status_code=400, detail="No question provided")
    
    try:
        # Use the intelligent agent to answer
        answer = agent.answer_question(question)
        
        return {
            "question": question,
            "answer": answer,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.post("/voice_ask")
async def voice_ask(audio_file: UploadFile = File(...)):
    """
    Voice input endpoint - converts speech to text and answers
    """
    if not audio_file:
        raise HTTPException(status_code=400, detail="No audio file provided")

    try:
        # Read and process audio
        audio_content = await audio_file.read()
        
        # Convert to text
        if audio_file.content_type == "audio/wav":
            audio_segment = AudioSegment.from_wav(io.BytesIO(audio_content))
        elif audio_file.content_type == "audio/webm":
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_content), format="webm")
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported audio format: {audio_file.content_type}")

        wav_audio_buffer = io.BytesIO()
        audio_segment.export(wav_audio_buffer, format="wav")
        wav_audio_buffer.seek(0)

        recognizer = sr.Recognizer()
        
        with sr.AudioFile(wav_audio_buffer) as source:
            audio_data = recognizer.record(source)
        
        try:
            question = recognizer.recognize_google(audio_data, language="en-IN")
            print(f"Recognized question: {question}")
        except sr.UnknownValueError:
            raise HTTPException(status_code=400, detail="Could not understand audio")
        except sr.RequestError as e:
            raise HTTPException(status_code=500, detail=f"Speech recognition error: {e}")

        # Get answer using the intelligent agent
        answer = agent.answer_question(question)

        # Convert answer to speech
        tts = gTTS(text=answer, lang='en')
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        return Response(content=audio_buffer.getvalue(), media_type="audio/mpeg")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing voice input: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "trainers_loaded": len(agent.trainer_df),
        "sessions_loaded": len(agent.session_df),
        "agent_ready": not agent.trainer_df.empty or not agent.session_df.empty
    }

@app.get("/data_info")
async def get_data_info():
    """Get information about loaded data"""
    return {
        "trainer_columns": list(agent.trainer_df.columns) if not agent.trainer_df.empty else [],
        "session_columns": list(agent.session_df.columns) if not agent.session_df.empty else [],
        "trainer_count": len(agent.trainer_df),
        "session_count": len(agent.session_df),
        "sample_trainer": agent.trainer_df.head(1).to_dict('records') if not agent.trainer_df.empty else {},
        "sample_session": agent.session_df.head(1).to_dict('records') if not agent.session_df.empty else {}
    }

if __name__ == "__main__":
    print("🚀 Starting Intelligent CSV AI Agent API...")
    print("📊 Data loaded:")
    print(f"   - Trainers: {len(agent.trainer_df)}")
    print(f"   - Sessions: {len(agent.session_df)}")
    print("\n🌐 Access the web interface at: http://localhost:8000")
    print("📖 API documentation at: http://localhost:8000/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
