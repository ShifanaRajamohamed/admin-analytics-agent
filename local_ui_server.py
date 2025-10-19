"""
Local UI Server for CSV AI Agent
Provides a web interface to interact with the intelligent CSV agent
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import Dict, List
import uvicorn
import pandas as pd
from csv_ai_agent import CSVIntelligentAgent
import json

# Initialize FastAPI app
app = FastAPI(
    title="CSV AI Agent - Local UI",
    description="Local web interface for the intelligent CSV AI agent",
    version="1.0.0"
)

# Initialize the AI agent
agent = CSVIntelligentAgent()

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main HTML interface"""
    return HTMLResponse("""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>CSV AI Agent - Local Interface</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            
            .container {
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                border-radius: 15px;
                box-shadow: 0 20px 40px rgba(0,0,0,0.1);
                overflow: hidden;
            }
            
            .header {
                background: linear-gradient(135deg, #2196F3, #21CBF3);
                color: white;
                padding: 30px;
                text-align: center;
            }
            
            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
            }
            
            .header p {
                font-size: 1.2em;
                opacity: 0.9;
            }
            
            .main-content {
                display: flex;
                min-height: 600px;
            }
            
            .sidebar {
                width: 300px;
                background: #f8f9fa;
                padding: 20px;
                border-right: 1px solid #e9ecef;
            }
            
            .chat-area {
                flex: 1;
                display: flex;
                flex-direction: column;
            }
            
            .domain-filter {
                margin-bottom: 20px;
            }
            
            .domain-filter h3 {
                margin-bottom: 15px;
                color: #333;
                font-size: 1.1em;
            }
            
            .domain-buttons {
                display: flex;
                flex-wrap: wrap;
                gap: 8px;
            }
            
            .domain-btn {
                padding: 8px 12px;
                border: 2px solid #e9ecef;
                background: white;
                border-radius: 20px;
                cursor: pointer;
                font-size: 0.9em;
                transition: all 0.3s;
            }
            
            .domain-btn:hover {
                border-color: #2196F3;
                background: #e3f2fd;
            }
            
            .domain-btn.active {
                background: #2196F3;
                color: white;
                border-color: #2196F3;
            }
            
            .quick-questions {
                margin-top: 20px;
            }
            
            .quick-questions h3 {
                margin-bottom: 15px;
                color: #333;
                font-size: 1.1em;
            }
            
            .quick-btn {
                display: block;
                width: 100%;
                padding: 10px;
                margin-bottom: 8px;
                background: white;
                border: 1px solid #ddd;
                border-radius: 8px;
                cursor: pointer;
                text-align: left;
                font-size: 0.9em;
                transition: all 0.3s;
            }
            
            .quick-btn:hover {
                background: #f0f8ff;
                border-color: #2196F3;
            }
            
            .chat-messages {
                flex: 1;
                padding: 20px;
                overflow-y: auto;
                max-height: 400px;
                background: #fafafa;
            }
            
            .message {
                margin-bottom: 15px;
                padding: 15px;
                border-radius: 10px;
                max-width: 80%;
            }
            
            .user-message {
                background: #e3f2fd;
                margin-left: auto;
                text-align: right;
            }
            
            .bot-message {
                background: white;
                border: 1px solid #e9ecef;
                white-space: pre-line;
            }
            
            .input-area {
                padding: 20px;
                border-top: 1px solid #e9ecef;
                background: white;
            }
            
            .input-container {
                display: flex;
                gap: 10px;
                align-items: center;
            }
            
            .question-input {
                flex: 1;
                padding: 15px;
                border: 2px solid #e9ecef;
                border-radius: 25px;
                font-size: 1em;
                outline: none;
                transition: border-color 0.3s;
            }
            
            .question-input:focus {
                border-color: #2196F3;
            }
            
            .send-btn {
                padding: 15px 25px;
                background: #2196F3;
                color: white;
                border: none;
                border-radius: 25px;
                cursor: pointer;
                font-size: 1em;
                transition: background 0.3s;
            }
            
            .send-btn:hover {
                background: #1976D2;
            }
            
            .send-btn:disabled {
                background: #ccc;
                cursor: not-allowed;
            }
            
            .stats {
                background: #e8f5e8;
                padding: 15px;
                border-radius: 8px;
                margin-bottom: 20px;
            }
            
            .stats h3 {
                color: #2e7d32;
                margin-bottom: 10px;
            }
            
            .loading {
                display: none;
                text-align: center;
                padding: 20px;
                color: #666;
            }
            
            .loading.show {
                display: block;
            }
            
            @media (max-width: 768px) {
                .main-content {
                    flex-direction: column;
                }
                
                .sidebar {
                    width: 100%;
                }
                
                .domain-buttons {
                    justify-content: center;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🤖 CSV AI Agent</h1>
                <p>Intelligent trainer data analysis with domain filtering</p>
            </div>
            
            <div class="main-content">
                <div class="sidebar">
                    <div class="stats" id="dataStats">
                        <h3>📊 Data Loaded</h3>
                        <p>Loading...</p>
                    </div>
                    
                    <div class="domain-filter">
                        <h3>🎯 Filter by Domain</h3>
                        <div class="domain-buttons" id="domainButtons">
                            <!-- Domain buttons will be populated by JavaScript -->
                        </div>
                    </div>
                    
                    <div class="quick-questions">
                        <h3>💡 Quick Questions</h3>
                        <button class="quick-btn" onclick="askQuestion('Who can teach blockchain?')">
                            Who can teach blockchain?
                        </button>
                        <button class="quick-btn" onclick="askQuestion('Show me DevOps trainers')">
                            Show me DevOps trainers
                        </button>
                        <button class="quick-btn" onclick="askQuestion('Which trainer is most experienced?')">
                            Most experienced trainer?
                        </button>
                        <button class="quick-btn" onclick="askQuestion('What is the cost for AI training?')">
                            AI training costs?
                        </button>
                        <button class="quick-btn" onclick="askQuestion('Show me online sessions')">
                            Show online sessions
                        </button>
                        <button class="quick-btn" onclick="askQuestion('List all trainers')">
                            List all trainers
                        </button>
                    </div>
                </div>
                
                <div class="chat-area">
                    <div class="chat-messages" id="chatMessages">
                        <div class="message bot-message">
                            <strong>🤖 AI Agent:</strong> Hello! I'm ready to help you analyze your trainer data. Ask me anything or use the domain filters and quick questions on the left!
                        </div>
                    </div>
                    
                    <div class="loading" id="loading">
                        <p>🤔 AI is thinking...</p>
                    </div>
                    
                    <div class="input-area">
                        <div class="input-container">
                            <input 
                                type="text" 
                                class="question-input" 
                                id="questionInput" 
                                placeholder="Ask me anything about trainers (e.g., 'Who can teach React?')"
                                onkeypress="handleKeyPress(event)"
                            >
                            <button class="send-btn" id="sendBtn" onclick="sendQuestion()">
                                Send
                            </button>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            let selectedDomain = null;
            
            // Initialize the interface
            async function init() {
                await loadDataStats();
                await loadDomains();
            }
            
            // Load data statistics
            async function loadDataStats() {
                try {
                    const response = await fetch('/api/stats');
                    const stats = await response.json();
                    
                    document.getElementById('dataStats').innerHTML = `
                        <h3>📊 Data Loaded</h3>
                        <p><strong>Trainers:</strong> ${stats.trainer_count}</p>
                        <p><strong>Sessions:</strong> ${stats.session_count}</p>
                        <p><strong>Domains:</strong> ${stats.domain_count}</p>
                    `;
                } catch (error) {
                    console.error('Error loading stats:', error);
                }
            }
            
            // Load available domains
            async function loadDomains() {
                try {
                    const response = await fetch('/api/domains');
                    const domains = await response.json();
                    
                    const domainButtons = document.getElementById('domainButtons');
                    domainButtons.innerHTML = '';
                    
                    // Add "All" button
                    const allBtn = document.createElement('button');
                    allBtn.className = 'domain-btn active';
                    allBtn.textContent = 'All';
                    allBtn.onclick = () => selectDomain(null, allBtn);
                    domainButtons.appendChild(allBtn);
                    
                    // Add domain buttons
                    domains.forEach(domain => {
                        const btn = document.createElement('button');
                        btn.className = 'domain-btn';
                        btn.textContent = domain;
                        btn.onclick = () => selectDomain(domain, btn);
                        domainButtons.appendChild(btn);
                    });
                } catch (error) {
                    console.error('Error loading domains:', error);
                }
            }
            
            // Select a domain filter
            function selectDomain(domain, button) {
                // Update active button
                document.querySelectorAll('.domain-btn').forEach(btn => {
                    btn.classList.remove('active');
                });
                button.classList.add('active');
                
                selectedDomain = domain;
                
                // Auto-ask about the selected domain
                if (domain) {
                    askQuestion(`Show me all ${domain} trainers`);
                }
            }
            
            // Add message to chat
            function addMessage(message, isUser = false) {
                const chatMessages = document.getElementById('chatMessages');
                const messageDiv = document.createElement('div');
                messageDiv.className = 'message ' + (isUser ? 'user-message' : 'bot-message');
                
                if (isUser) {
                    messageDiv.innerHTML = `<strong>You:</strong> ${message}`;
                } else {
                    messageDiv.innerHTML = `<strong>🤖 AI Agent:</strong> ${message}`;
                }
                
                chatMessages.appendChild(messageDiv);
                chatMessages.scrollTop = chatMessages.scrollHeight;
            }
            
            // Ask a predefined question
            function askQuestion(question) {
                document.getElementById('questionInput').value = question;
                sendQuestion();
            }
            
            // Handle Enter key press
            function handleKeyPress(event) {
                if (event.key === 'Enter') {
                    sendQuestion();
                }
            }
            
            // Send question to AI
            async function sendQuestion() {
                const input = document.getElementById('questionInput');
                const sendBtn = document.getElementById('sendBtn');
                const loading = document.getElementById('loading');
                
                const question = input.value.trim();
                if (!question) return;
                
                // Add user message
                addMessage(question, true);
                input.value = '';
                
                // Show loading
                sendBtn.disabled = true;
                loading.classList.add('show');
                
                try {
                    const response = await fetch('/api/ask', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            question: question,
                            domain_filter: selectedDomain
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        addMessage(data.answer);
                    } else {
                        addMessage(`Error: ${data.detail}`);
                    }
                } catch (error) {
                    addMessage(`Error: ${error.message}`);
                } finally {
                    // Hide loading
                    sendBtn.disabled = false;
                    loading.classList.remove('show');
                }
            }
            
            // Initialize when page loads
            window.onload = init;
        </script>
    </body>
    </html>
    """)

@app.get("/api/stats")
async def get_stats():
    """Get data statistics"""
    try:
        domains = agent.trainer_df['Domain'].unique().tolist() if not agent.trainer_df.empty else []
        
        return {
            "trainer_count": len(agent.trainer_df),
            "session_count": len(agent.session_df),
            "domain_count": len(domains),
            "domains": domains
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/domains")
async def get_domains():
    """Get available domains"""
    try:
        if agent.trainer_df.empty:
            return []
        
        domains = agent.trainer_df['Domain'].unique().tolist()
        return sorted(domains)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ask")
async def ask_question(request: Dict):
    """Ask a question to the AI agent"""
    try:
        question = request.get("question", "").strip()
        domain_filter = request.get("domain_filter")
        
        if not question:
            raise HTTPException(status_code=400, detail="No question provided")
        
        # If domain filter is applied, modify the question
        if domain_filter:
            # Create a domain-specific version of the agent
            filtered_agent = CSVIntelligentAgent()
            
            # Filter trainer data by domain
            if not filtered_agent.trainer_df.empty:
                filtered_agent.trainer_df = filtered_agent.trainer_df[
                    filtered_agent.trainer_df['Domain'] == domain_filter
                ]
            
            # Filter session data by trainers in that domain
            if not filtered_agent.session_df.empty and not filtered_agent.trainer_df.empty:
                domain_trainers = filtered_agent.trainer_df['Name'].tolist()
                filtered_agent.session_df = filtered_agent.session_df[
                    filtered_agent.session_df['Trainer Name'].isin(domain_trainers)
                ]
            
            answer = filtered_agent.answer_question(question)
            
            # Add domain filter info to answer
            if filtered_agent.trainer_df.empty:
                answer = f"No trainers found in '{domain_filter}' domain."
            else:
                answer = f"🎯 **Filtered by {domain_filter} domain:**\n\n" + answer
        else:
            # Use the full agent
            answer = agent.answer_question(question)
        
        return {
            "question": question,
            "answer": answer,
            "domain_filter": domain_filter,
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.get("/api/trainers")
async def get_trainers():
    """Get all trainers"""
    try:
        if agent.trainer_df.empty:
            return []
        
        return agent.trainer_df.to_dict('records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sessions")
async def get_sessions():
    """Get all sessions"""
    try:
        if agent.session_df.empty:
            return []
        
        return agent.session_df.to_dict('records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/trainers/domain/{domain}")
async def get_trainers_by_domain(domain: str):
    """Get trainers by specific domain"""
    try:
        if agent.trainer_df.empty:
            return []
        
        filtered_trainers = agent.trainer_df[
            agent.trainer_df['Domain'].str.lower() == domain.lower()
        ]
        
        return filtered_trainers.to_dict('records')
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("🚀 Starting CSV AI Agent Local UI Server...")
    print(f"📊 Data loaded:")
    print(f"   - Trainers: {len(agent.trainer_df)}")
    print(f"   - Sessions: {len(agent.session_df)}")
    
    if not agent.trainer_df.empty:
        domains = agent.trainer_df['Domain'].unique()
        print(f"   - Domains: {', '.join(domains)}")
    
    print("\n🌐 Access the web interface at: http://localhost:8001")
    print("📖 API documentation at: http://localhost:8001/docs")
    print("\n✨ Features:")
    print("   - Domain-based filtering")
    print("   - Natural language questions")
    print("   - Interactive web interface")
    print("   - Real-time AI responses")
    
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=False)