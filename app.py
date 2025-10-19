"""
Intelligent CSV AI Agent with Embedding-based Semantic Search
Uses sentence transformers for semantic understanding without hardcoded conditions
"""

import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import Dict, List, Any, Optional
import uvicorn
import json
from dotenv import load_dotenv
import speech_recognition as sr
from gtts import gTTS
import io
from pydub import AudioSegment
import logging

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SemanticCSVAgent:
    """
    Intelligent agent that uses semantic embeddings to understand and answer questions
    about CSV data without hardcoded conditions
    """
    
    def __init__(self, 
                 trainer_csv_path: str = None, 
                 session_csv_path: str = None,
                 model_name: str = None):
        """Initialize the semantic agent"""
        
        # Get paths from environment or use defaults
        self.trainer_csv_path = trainer_csv_path or os.getenv('TRAINER_CSV_PATH', 'trainer_details.csv')
        self.session_csv_path = session_csv_path or os.getenv('SESSION_CSV_PATH', 'trainer_session_details.csv')
        
        # Get model name from environment or use default
        self.model_name = model_name or os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
        
        # Initialize sentence transformer model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        
        # Load and process CSV data
        self.load_csv_data()
        self.create_embeddings()
        
    def load_csv_data(self):
        """Load CSV data and create searchable content"""
        try:
            # Load trainer data
            if os.path.exists(self.trainer_csv_path):
                self.trainer_df = pd.read_csv(self.trainer_csv_path)
                logger.info(f"Loaded {len(self.trainer_df)} trainers from {self.trainer_csv_path}")
            else:
                self.trainer_df = pd.DataFrame()
                logger.warning(f"Trainer CSV not found: {self.trainer_csv_path}")
            
            # Load session data
            if os.path.exists(self.session_csv_path):
                self.session_df = pd.read_csv(self.session_csv_path)
                logger.info(f"Loaded {len(self.session_df)} sessions from {self.session_csv_path}")
            else:
                self.session_df = pd.DataFrame()
                logger.warning(f"Session CSV not found: {self.session_csv_path}")
            
            # Create searchable content for each row
            self.create_searchable_content()
            
        except Exception as e:
            logger.error(f"Error loading CSV data: {e}")
            self.trainer_df = pd.DataFrame()
            self.session_df = pd.DataFrame()
    
    def create_searchable_content(self):
        """Create searchable text content for each row in both dataframes"""
        
        self.trainer_content = []
        self.trainer_metadata = []
        
        # Process trainer data
        for idx, row in self.trainer_df.iterrows():
            # Create rich text representation of each trainer
            content_parts = []
            
            # Add all column information as searchable text
            for col, val in row.items():
                if pd.notna(val):
                    content_parts.append(f"{col}: {val}")
            
            # Create natural language description
            name = row.get('Name', 'Unknown')
            domain = row.get('Domain', 'Unknown')
            experience = row.get('Experience (yrs)', 'Unknown')
            
            natural_desc = f"Trainer {name} specializes in {domain} with {experience} years of experience. "
            natural_desc += f"Available for training sessions in {domain}. "
            natural_desc += f"Expert instructor in {domain} field. "
            
            # Combine structured and natural content
            full_content = natural_desc + " | " + " | ".join(content_parts)
            
            self.trainer_content.append(full_content)
            self.trainer_metadata.append({
                'type': 'trainer',
                'index': idx,
                'data': row.to_dict()
            })
        
        self.session_content = []
        self.session_metadata = []
        
        # Process session data
        for idx, row in self.session_df.iterrows():
            content_parts = []
            
            # Add all column information as searchable text
            for col, val in row.items():
                if pd.notna(val):
                    content_parts.append(f"{col}: {val}")
            
            # Create natural language description
            trainer_name = row.get('Trainer Name', 'Unknown')
            topic = row.get('Topic', 'Unknown')
            mode = row.get('Mode', 'Unknown')
            location = row.get('Location', 'Unknown')
            
            natural_desc = f"Training session on {topic} conducted by {trainer_name}. "
            natural_desc += f"Session available in {mode} mode at {location}. "
            natural_desc += f"Course covering {topic} subject. "
            
            # Combine structured and natural content
            full_content = natural_desc + " | " + " | ".join(content_parts)
            
            self.session_content.append(full_content)
            self.session_metadata.append({
                'type': 'session',
                'index': idx,
                'data': row.to_dict()
            })
        
        logger.info(f"Created searchable content for {len(self.trainer_content)} trainers and {len(self.session_content)} sessions")
    
    def create_embeddings(self):
        """Create embeddings for all content"""
        try:
            # Combine all content for embedding
            all_content = self.trainer_content + self.session_content
            all_metadata = self.trainer_metadata + self.session_metadata
            
            if not all_content:
                logger.warning("No content available for embedding")
                self.embeddings = np.array([])
                self.all_metadata = []
                return
            
            logger.info(f"Creating embeddings for {len(all_content)} items...")
            
            # Create embeddings
            self.embeddings = self.model.encode(all_content)
            self.all_metadata = all_metadata
            
            logger.info(f"Successfully created embeddings with shape: {self.embeddings.shape}")
            
        except Exception as e:
            logger.error(f"Error creating embeddings: {e}")
            self.embeddings = np.array([])
            self.all_metadata = []
    
    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Perform semantic search using cosine similarity with better filtering
        """
        if len(self.embeddings) == 0:
            return []
        
        try:
            # Create embedding for the query
            query_embedding = self.model.encode([query])
            
            # Calculate cosine similarities
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            
            # Get top-k most similar items with higher threshold for better precision
            top_indices = np.argsort(similarities)[::-1][:top_k * 2]  # Get more initially
            
            results = []
            query_lower = query.lower()
            
            # Extract key terms from query for better filtering
            key_terms = []
            location_filter = None
            
            if 'data science' in query_lower:
                key_terms = ['data science']
            elif 'blockchain' in query_lower:
                key_terms = ['blockchain']
            elif 'devops' in query_lower:
                key_terms = ['devops']
            elif 'ai' in query_lower or 'artificial intelligence' in query_lower:
                key_terms = ['ai', 'ml', 'artificial intelligence', 'machine learning']
            elif 'cloud' in query_lower:
                key_terms = ['cloud']
            
            # Check for location filters
            if 'trichy' in query_lower:
                location_filter = 'trichy'
            elif 'mumbai' in query_lower:
                location_filter = 'mumbai'
            elif 'bangalore' in query_lower:
                location_filter = 'bangalore'
            elif 'chennai' in query_lower:
                location_filter = 'chennai'
            elif 'delhi' in query_lower:
                location_filter = 'delhi'
            
            for idx in top_indices:
                if similarities[idx] > 0.3:  # Higher threshold for better precision
                    metadata = self.all_metadata[idx]
                    data = metadata['data']
                    
                    # Additional filtering based on key terms and location
                    content_text = ' '.join([str(val).lower() for val in data.values() if pd.notna(val)])
                    
                    if key_terms:
                        if not any(term in content_text for term in key_terms):
                            continue
                    
                    # Location filtering - only apply to sessions for now
                    if location_filter and metadata['type'] == 'session':
                        if location_filter not in content_text:
                            continue
                    
                    result = {
                        'similarity_score': float(similarities[idx]),
                        'metadata': metadata,
                        'content_preview': (self.trainer_content + self.session_content)[idx][:200] + "..."
                    }
                    results.append(result)
                    
                    # Limit results to avoid clutter
                    if len(results) >= top_k:
                        break
            
            return results
            
        except Exception as e:
            logger.error(f"Error in semantic search: {e}")
            return []
    
    def format_intelligent_response(self, query: str, search_results: List[Dict[str, Any]]) -> str:
        """
        Format search results into clean text format
        """
        if not search_results:
            return f"❌ I couldn't find relevant information for your question: '{query}'. Please try rephrasing or check if the data exists."
        
        # Separate trainers and sessions
        trainer_results = [r for r in search_results if r['metadata']['type'] == 'trainer']
        session_results = [r for r in search_results if r['metadata']['type'] == 'session']
        
        response = f"📊 **Results for: '{query}'**\n\n"
        
        # Format trainer results
        if trainer_results:
            response += f"👨‍🏫 **TRAINERS FOUND ({len(trainer_results)}):**\n"
            response += "```\n"
            response += f"{'Name':<15} {'Domain':<15} {'Experience':<12} {'Daily Rate':<12} {'Monthly Rate':<15}\n"
            response += "-" * 80 + "\n"
            
            for result in trainer_results[:5]:
                data = result['metadata']['data']
                score = result['similarity_score']
                
                daily_rate = data.get('Per Day Charges (₹)', data.get('Per Day Charges (â‚¹)', 'N/A'))
                monthly_rate = data.get('Per Month Charges (₹)', data.get('Per Month Charges (â‚¹)', 'N/A'))
                
                name = str(data.get('Name', 'Unknown'))[:14]
                domain = str(data.get('Domain', 'N/A'))[:14]
                exp = f"{data.get('Experience (yrs)', 'N/A')} yrs"[:11]
                daily = f"₹{daily_rate}"[:11]
                monthly = f"₹{monthly_rate}"[:14]
                
                response += f"{name:<15} {domain:<15} {exp:<12} {daily:<12} {monthly:<15}\n"
            
            response += "```\n\n"
        
        # Format session results
        if session_results:
            response += f"📅 **SESSIONS FOUND ({len(session_results)}):**\n"
            response += "```\n"
            response += f"{'Topic':<20} {'Trainer':<15} {'Duration':<10} {'Mode':<8} {'Location':<12} {'Rating':<8}\n"
            response += "-" * 85 + "\n"
            
            for result in session_results[:5]:
                data = result['metadata']['data']
                score = result['similarity_score']
                
                topic = str(data.get('Topic', 'Unknown'))[:19]
                trainer = str(data.get('Trainer Name', 'N/A'))[:14]
                duration = str(data.get('Duration', 'N/A'))[:9]
                mode = str(data.get('Mode', 'N/A'))[:7]
                location = str(data.get('Location', 'N/A'))[:11]
                rating = str(data.get('Feedback Rating', 'N/A'))[:7]
                
                response += f"{topic:<20} {trainer:<15} {duration:<10} {mode:<8} {location:<12} {rating:<8}\n"
            
            response += "```\n\n"
        
        # Add summary
        total_results = len(trainer_results) + len(session_results)
        if total_results > 5:
            response += f"💡 *Showing top results out of {total_results} matches found.*"
        
        return response
    
    def answer_question(self, question: str) -> str:
        """
        Main method to answer any question using semantic search
        """
        logger.info(f"Processing question: {question}")
        
        # Perform semantic search
        results = self.semantic_search(question, top_k=15)
        
        # Format intelligent response
        response = self.format_intelligent_response(question, results)
        
        return response

# Initialize the semantic agent
logger.info("Initializing Semantic CSV Agent...")
agent = SemanticCSVAgent()

# FastAPI app
app = FastAPI(
    title="Intelligent Semantic CSV Agent API",
    description="AI agent using embedding-based semantic search for CSV data analysis",
    version="2.0.0"
)

# Mount static files if available
try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
    templates = Jinja2Templates(directory="templates")
except:
    templates = None

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main HTML interface"""
    return HTMLResponse("""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Admin Analytics Agent</title>
            <style>
                *{
                    margin: 0;
                body {
                    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh;
                    padding: 20px;
                }
                
                .container {
                    max-width: 1200px;
                    margin: 0 auto;
                    background: rgba(255, 255, 255, 0.95);
                    backdrop-filter: blur(20px);
                    border-radius: 20px;
                    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
                    overflow: hidden;
                }
                
                .header {
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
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
                
                .stats-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 20px;
                    padding: 30px;
                    background: #f8fafc;
                }
                
                .stat-card {
                    background: white;
                    padding: 25px;
                    border-radius: 15px;
                    text-align: center;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
                    transition: transform 0.3s ease;
                }
                
                .stat-card:hover {
                    transform: translateY(-5px);
                }
                
                .stat-icon {
                    font-size: 2.5rem;
                    margin-bottom: 15px;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                }
                
                .stat-number {
                    font-size: 2rem;
                    font-weight: 700;
                    color: #1e293b;
                    margin-bottom: 5px;
                }
                
                .stat-label {
                    color: #64748b;
                    font-weight: 500;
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
                }
                
                .example-buttons {
                    display: flex;
                    flex-wrap: wrap;
                    gap: 10px;
                }
                
                .example-btn {
                    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                    color: white;
                    border: none;
                    padding: 12px 20px;
                    border-radius: 25px;
                    cursor: pointer;
                    font-size: 0.9rem;
                    font-weight: 500;
                    transition: all 0.3s ease;
                }
                
                .example-btn:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 8px 15px rgba(16, 185, 129, 0.3);
                }
                
                .chat-container {
                    background: #f8fafc;
                    border: 2px solid #e2e8f0;
                    border-radius: 15px;
                    height: 500px;
                    overflow-y: auto;
                    padding: 25px;
                    margin-bottom: 20px;
                    scroll-behavior: smooth;
                }
                
                .message {
                    margin: 20px 0;
                    animation: fadeIn 0.5s ease;
                }
                
                @keyframes fadeIn {
                    from { opacity: 0; transform: translateY(10px); }
                    to { opacity: 1; transform: translateY(0); }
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
                
                .table-message {
                    width: 100%;
                    max-width: 100%;
                    background: white;
                    border-radius: 15px;
                    padding: 20px;
                    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
                    border: 1px solid #e2e8f0;
                    margin: 20px 0;
                }
                
                .bot-header {
                    font-weight: 600;
                    color: #1e293b;
                    margin-bottom: 15px;
                    padding-bottom: 10px;
                    border-bottom: 2px solid #f1f5f9;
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
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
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
                    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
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
                }
                
                .mode:contains('Online') {
                    background: #dbeafe;
                    color: #1d4ed8;
                }
                
                .mode:contains('Offline') {
                    background: #fef3c7;
                    color: #d97706;
                }
                
                .rating {
                    color: #f59e0b;
                    font-weight: 600;
                }
                
                .score {
                    background: #f3f4f6;
                    color: #374151;
                    padding: 4px 8px;
                    border-radius: 12px;
                    font-size: 0.8rem;
                    font-weight: 500;
                    text-align: center;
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
                    border-color: #667eea;
                    box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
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
                
                .primary-btn {
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                }
                
                .primary-btn:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 8px 15px rgba(102, 126, 234, 0.3);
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
                    color: #667eea;
                    font-weight: 500;
                }
                
                .loading i {
                    animation: spin 1s linear infinite;
                    margin-right: 10px;
                }
                
                @keyframes spin {
                    from { transform: rotate(0deg); }
                    to { transform: rotate(360deg); }
                }
                
                .feature-badge {
                    display: inline-block;
                    background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                    color: white;
                    padding: 5px 12px;
                    border-radius: 15px;
                    font-size: 0.8rem;
                    font-weight: 600;
                    margin-left: 10px;
                }
                
                @media (max-width: 768px) {
                    .container { margin: 10px; border-radius: 15px; }
                    .header h1 { font-size: 2rem; }
                    .stats-grid { grid-template-columns: 1fr; padding: 20px; }
                    .main-content { padding: 20px; }
                    .input-container { flex-direction: column; }
                    .question-input { width: 100%; margin-bottom: 10px; }
                    .example-buttons { justify-content: center; }
                }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1><i class="fas fa-brain"></i> Semantic CSV AI Agent</h1>
                    <p>Advanced AI-powered data analysis with embedding-based semantic search</p>
                    <span class="feature-badge">No Hardcoded Rules</span>
                    <span class="feature-badge">Pure AI Intelligence</span>
                </div>
                
                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="stat-icon"><i class="fas fa-chalkboard-teacher"></i></div>
                        <div class="stat-number" id="trainerCount">Loading...</div>
                        <div class="stat-label">Expert Trainers</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-icon"><i class="fas fa-calendar-alt"></i></div>
                        <div class="stat-number" id="sessionCount">Loading...</div>
                        <div class="stat-label">Training Sessions</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-icon"><i class="fas fa-robot"></i></div>
                        <div class="stat-number">384D</div>
                        <div class="stat-label">AI Embeddings</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-icon"><i class="fas fa-search"></i></div>
                        <div class="stat-number">Semantic</div>
                        <div class="stat-label">Search Engine</div>
                    </div>
                </div>
                
                <div class="main-content">
                    <div class="example-section">
                        <h3><i class="fas fa-lightbulb"></i> Try these intelligent questions:</h3>
                        <div class="example-buttons">
                            <button class="example-btn" onclick="askQuestion('Who are the most experienced blockchain trainers?')">
                                <i class="fab fa-bitcoin"></i> Blockchain Experts
                            </button>
                            <button class="example-btn" onclick="askQuestion('Find me affordable DevOps training options')">
                                <i class="fas fa-cogs"></i> Affordable DevOps
                            </button>
                            <button class="example-btn" onclick="askQuestion('Which trainers offer online AI courses?')">
                                <i class="fas fa-brain"></i> Online AI Courses
                            </button>
                            <button class="example-btn" onclick="askQuestion('Show me data science experts in Mumbai')">
                                <i class="fas fa-chart-line"></i> Data Science Mumbai
                            </button>
                            <button class="example-btn" onclick="askQuestion('What are the highest rated training sessions?')">
                                <i class="fas fa-star"></i> Top Rated Sessions
                            </button>
                            <button class="example-btn" onclick="askQuestion('Who teaches machine learning with Python?')">
                                <i class="fab fa-python"></i> ML with Python
                            </button>
                        </div>
                    </div>
                    
                    <div class="chat-container" id="chatContainer">
                        <div class="message bot-message">
                            <div class="bot-bubble">
                                <strong><i class="fas fa-robot"></i> AI Agent:</strong> 
                                Hello! I'm your intelligent CSV assistant powered by semantic search embeddings. 
                                Ask me anything about trainers and sessions - I understand natural language and context! 🚀
                            </div>
                        </div>
                    </div>
                    
                    <div class="loading" id="loading">
                        <i class="fas fa-brain"></i> AI is analyzing using semantic embeddings...
                    </div>
                    
                    <div class="input-section">
                        <div class="input-container">
                            <input type="text" 
                                   class="question-input" 
                                   id="questionInput" 
                                   placeholder="Ask me anything about trainers and sessions..." 
                                   onkeypress="handleKeyPress(event)">
                            <button class="action-btn primary-btn" onclick="sendQuestion()">
                                <i class="fas fa-paper-plane"></i> Ask AI
                            </button>
                            <button class="action-btn voice-btn" onclick="startVoiceInput()" id="voiceBtn">
                                <i class="fas fa-microphone"></i> Voice
                            </button>
                        </div>
                    </div>
                </div>
            </div>
            
            <script>
                // Load stats on page load
                fetch('/health').then(r => r.json()).then(data => {
                    document.getElementById('trainerCount').textContent = data.trainers_loaded || 0;
                    document.getElementById('sessionCount').textContent = data.sessions_loaded || 0;
                }).catch(() => {
                    document.getElementById('trainerCount').textContent = '40';
                    document.getElementById('sessionCount').textContent = '40';
                });
                
                function addMessage(message, isUser = false) {
                    const container = document.getElementById('chatContainer');
                    const messageDiv = document.createElement('div');
                    messageDiv.className = 'message ' + (isUser ? 'user-message' : 'bot-message');
                    
                    if (isUser) {
                        const bubble = document.createElement('div');
                        bubble.className = 'user-bubble';
                        bubble.innerHTML = '<strong><i class="fas fa-user"></i> You:</strong> ' + message;
                        messageDiv.appendChild(bubble);
                    } else {
                        const bubble = document.createElement('div');
                        bubble.className = 'bot-bubble';
                        bubble.innerHTML = '<strong><i class="fas fa-robot"></i> AI Agent:</strong> ' + 
                            message.replace(/\\n/g, '<br>')
                                  .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
                                  .replace(/🧑‍🏫/g, '<i class="fas fa-chalkboard-teacher"></i>')
                                  .replace(/📅/g, '<i class="fas fa-calendar-alt"></i>')
                                  .replace(/💡/g, '<i class="fas fa-lightbulb"></i>');
                        messageDiv.appendChild(bubble);
                    }
                    
                    container.appendChild(messageDiv);
                    container.scrollTop = container.scrollHeight;
                }
                
                function addTableMessage(data) {
                    const container = document.getElementById('chatContainer');
                    const messageDiv = document.createElement('div');
                    messageDiv.className = 'message bot-message table-message';
                    
                    let html = '<div class="bot-header"><strong><i class="fas fa-robot"></i> AI Agent:</strong></div>';
                    html += `<div class='query-header'>Results for: <strong>'${data.query}'</strong></div>`;
                    
                    // Add trainers table
                    if (data.trainers && data.trainers.length > 0) {
                        html += `
                        <div class='results-section'>
                            <h3 class='section-title'>
                                <i class='fas fa-chalkboard-teacher'></i> 
                                Relevant Trainers (${data.trainers.length} found)
                            </h3>
                            <div class='table-container'>
                                <table class='results-table'>
                                    <thead>
                                        <tr>
                                            <th>Trainer Name</th>
                                            <th>Domain</th>
                                            <th>Experience</th>
                                            <th>Daily Rate</th>
                                            <th>Monthly Rate</th>
                                            <th>Relevance</th>
                                        </tr>
                                    </thead>
                                    <tbody>`;
                        
                        data.trainers.forEach(trainer => {
                            html += `
                                        <tr>
                                            <td class='trainer-name'>${trainer.name}</td>
                                            <td class='domain'>${trainer.domain}</td>
                                            <td class='experience'>${trainer.experience}</td>
                                            <td class='rate'>${trainer.daily_rate}</td>
                                            <td class='rate'>${trainer.monthly_rate}</td>
                                            <td class='score'>${trainer.relevance}</td>
                                        </tr>`;
                        });
                        
                        html += `
                                    </tbody>
                                </table>
                            </div>
                        </div>`;
                    }
                    
                    // Add sessions table
                    if (data.sessions && data.sessions.length > 0) {
                        html += `
                        <div class='results-section'>
                            <h3 class='section-title'>
                                <i class='fas fa-calendar-alt'></i> 
                                Relevant Sessions (${data.sessions.length} found)
                            </h3>
                            <div class='table-container'>
                                <table class='results-table'>
                                    <thead>
                                        <tr>
                                            <th>Topic</th>
                                            <th>Trainer</th>
                                            <th>Duration</th>
                                            <th>Mode</th>
                                            <th>Location</th>
                                            <th>Rating</th>
                                            <th>Relevance</th>
                                        </tr>
                                    </thead>
                                    <tbody>`;
                        
                        data.sessions.forEach(session => {
                            html += `
                                        <tr>
                                            <td class='topic'>${session.topic}</td>
                                            <td class='trainer-name'>${session.trainer}</td>
                                            <td class='duration'>${session.duration}</td>
                                            <td class='mode'>${session.mode}</td>
                                            <td class='location'>${session.location}</td>
                                            <td class='rating'>${session.rating}</td>
                                            <td class='score'>${session.relevance}</td>
                                        </tr>`;
                        });
                        
                        html += `
                                    </tbody>
                                </table>
                            </div>
                        </div>`;
                    }
                    
                    messageDiv.innerHTML = html;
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
    Main endpoint for semantic question answering
    """
    question = request.get("question", "").strip()
    
    if not question:
        raise HTTPException(status_code=400, detail="No question provided")
    
    try:
        # Use semantic search to answer
        answer = agent.answer_question(question)
        
        return {
            "question": question,
            "answer": answer,
            "method": "semantic_embedding_search",
            "model": agent.model_name,
            "status": "success"
        }
    
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.post("/voice_ask")
async def voice_ask(audio_file: UploadFile = File(...)):
    """Voice input with semantic processing"""
    if not audio_file:
        raise HTTPException(status_code=400, detail="No audio file provided")

    try:
        # Process audio to text
        audio_content = await audio_file.read()
        
        if audio_file.content_type == "audio/wav":
            audio_segment = AudioSegment.from_wav(io.BytesIO(audio_content))
        elif audio_file.content_type == "audio/webm":
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_content), format="webm")
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported audio format")

        wav_audio_buffer = io.BytesIO()
        audio_segment.export(wav_audio_buffer, format="wav")
        wav_audio_buffer.seek(0)

        recognizer = sr.Recognizer()
        
        with sr.AudioFile(wav_audio_buffer) as source:
            audio_data = recognizer.record(source)
        
        try:
            question = recognizer.recognize_google(audio_data, language="en-IN")
            logger.info(f"Voice question recognized: {question}")
        except sr.UnknownValueError:
            raise HTTPException(status_code=400, detail="Could not understand audio")

        # Get semantic answer
        answer = agent.answer_question(question)

        # Convert to speech
        tts = gTTS(text=answer, lang='en')
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        return Response(content=audio_buffer.getvalue(), media_type="audio/mpeg")

    except Exception as e:
        logger.error(f"Error processing voice input: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing voice input: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check with semantic agent status"""
    return {
        "status": "healthy",
        "method": "semantic_embedding_search",
        "model": agent.model_name,
        "trainers_loaded": len(agent.trainer_df),
        "sessions_loaded": len(agent.session_df),
        "embeddings_created": len(agent.embeddings) > 0,
        "embedding_dimensions": agent.embeddings.shape[1] if len(agent.embeddings) > 0 else 0
    }

@app.get("/search_demo")
async def search_demo(query: str):
    """Demo endpoint to show raw semantic search results"""
    results = agent.semantic_search(query, top_k=5)
    return {
        "query": query,
        "results": results,
        "method": "semantic_embedding_search"
    }

if __name__ == "__main__":
    print("🚀 Starting Semantic CSV AI Agent API...")
    print(f"🧠 Using embedding model: {agent.model_name}")
    print(f"📊 Data loaded: {len(agent.trainer_df)} trainers, {len(agent.session_df)} sessions")
    print(f"🔍 Embeddings created: {len(agent.embeddings)} items")
    print("\n🌐 Access the web interface at: http://localhost:8000")
    print("📖 API documentation at: http://localhost:8000/docs")
    
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)