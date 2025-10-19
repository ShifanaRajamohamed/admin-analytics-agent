"""
Simple CSV AI Agent - Clean and Error-Free
"""

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from typing import Dict
import uvicorn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

class SimpleCSVAgent:
    def __init__(self):
        """Initialize with CSV data"""
        try:
            self.trainer_df = pd.read_csv('trainer_details.csv')
            self.session_df = pd.read_csv('trainer_session_details.csv')
            print(f"✅ Loaded {len(self.trainer_df)} trainers and {len(self.session_df)} sessions")
            
            # Create search index
            self.create_search_index()
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            self.trainer_df = pd.DataFrame()
            self.session_df = pd.DataFrame()
    
    def create_search_index(self):
        """Create simple text search index"""
        # Combine all trainer text for search
        trainer_texts = []
        for _, row in self.trainer_df.iterrows():
            text = f"{row['Name']} {row['Domain']} {row['Experience (yrs)']} years experience"
            trainer_texts.append(text.lower())
        
        # Combine all session text for search
        session_texts = []
        for _, row in self.session_df.iterrows():
            text = f"{row['Trainer Name']} {row['Topic']} {row['Location']} {row['Mode']}"
            session_texts.append(text.lower())
        
        self.trainer_texts = trainer_texts
        self.session_texts = session_texts
    
    def search_trainers(self, query: str):
        """Search trainers based on query with precise matching"""
        query = query.lower().strip()
        results = []
        
        # Handle common synonyms and variations
        domain_mappings = {
            'data science': ['data science'],
            'machine learning': ['ai', 'ml', 'ai & ml'],
            'artificial intelligence': ['ai', 'ml', 'ai & ml'],
            'mobile app': ['mobile app dev'],
            'app development': ['mobile app dev'],
            'blockchain': ['blockchain'],
            'devops': ['devops'],
            'cloud': ['cloud computing'],
            'big data': ['big data'],
            'full stack': ['full stack dev'],
            'frontend': ['frontend', 'ui/ux'],
            'backend': ['backend'],
            'testing': ['qa & testing'],
            'network': ['network engg']
        }
        
        # Find the most relevant domain keywords
        search_domains = []
        for key, domains in domain_mappings.items():
            if key in query:
                search_domains.extend(domains)
        
        # If no specific mapping found, use query words directly
        if not search_domains:
            search_domains = [word for word in query.split() if len(word) > 2]
        
        for i, (_, row) in enumerate(self.trainer_df.iterrows()):
            if i >= len(self.trainer_texts):
                continue
            
            domain = str(row.get('Domain', '')).lower()
            name = str(row.get('Name', '')).lower()
            
            # Calculate relevance score
            score = 0
            
            # Exact domain match gets highest score
            for search_term in search_domains:
                if search_term in domain:
                    score += 10  # High score for domain match
                elif search_term in name:
                    score += 5   # Medium score for name match
            
            # Only include results with meaningful scores
            if score >= 5:  # Only show if there's a good match
                results.append({
                    'row': row,
                    'score': score
                })
        
        # Sort by score and return top results
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:3]  # Top 3 most relevant results
    
    def search_sessions(self, query: str):
        """Search sessions based on query with precise matching"""
        query = query.lower().strip()
        results = []
        
        # Topic mappings for better session matching
        topic_mappings = {
            'mobile app': ['mobile', 'app', 'android', 'ios', 'flutter'],
            'data science': ['data cleaning', 'ml', 'machine learning', 'intro to ml'],
            'blockchain': ['blockchain'],
            'devops': ['docker', 'k8s', 'kubernetes', 'aws', 'azure', 'cloud'],
            'frontend': ['frontend', 'react', 'javascript', 'js'],
            'backend': ['backend', 'api', 'server'],
            'testing': ['testing', 'qa'],
            'analytics': ['tableau', 'power bi', 'reporting']
        }
        
        # Find relevant topic keywords
        search_topics = []
        for key, topics in topic_mappings.items():
            if key in query:
                search_topics.extend(topics)
        
        # If no specific mapping, use query words
        if not search_topics:
            search_topics = [word for word in query.split() if len(word) > 2]
        
        for i, (_, row) in enumerate(self.session_df.iterrows()):
            if i >= len(self.session_texts):
                continue
            
            topic = str(row.get('Topic', '')).lower()
            trainer = str(row.get('Trainer Name', '')).lower()
            
            score = 0
            
            # Check if any search topic matches the session topic
            for search_term in search_topics:
                if search_term in topic:
                    score += 10  # High score for topic match
                elif search_term in trainer:
                    score += 3   # Lower score for trainer name match
            
            # Only include sessions with good relevance
            if score >= 8:  # Higher threshold for sessions
                results.append({
                    'row': row,
                    'score': score
                })
        
        # Sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:3]  # Top 3 most relevant sessions
    
    def answer_question(self, question: str) -> str:
        """Answer question based on CSV data"""
        try:
            print(f"🔍 Processing: {question}")
            
            if not question or question.strip() == "":
                return "❌ Please ask a question about trainers or sessions."
            
            question_lower = question.lower()
            
            # Handle count/quantity questions
            if any(word in question_lower for word in ['how many', 'count', 'total', 'number of']):
                return self.handle_count_question(question)
            
            # Handle location-based questions
            if any(word in question_lower for word in ['tamilnadu', 'tamil nadu', 'trichy', 'chennai', 'mumbai', 'bangalore', 'delhi', 'pune', 'kolkata', 'hyderabad', 'jaipur', 'ahmedabad']):
                return self.handle_location_question(question)
            
            # Handle general listing questions
            if any(phrase in question_lower for phrase in ['show all', 'list all', 'all trainers', 'all sessions']):
                return self.handle_list_question(question)
            
            # Regular domain-based search
            trainer_results = self.search_trainers(question)
            session_results = self.search_sessions(question)
            
            if not trainer_results and not session_results:
                return f"❌ No results found for '{question}'. Try keywords like 'data science', 'blockchain', 'DevOps', 'mobile app', or ask about locations like 'trainers in Mumbai'."
            
            response = f"📊 **Results for: '{question}'**\n\n"
            
            # Format trainer results
            if trainer_results:
                response += f"👨‍🏫 **TRAINERS ({len(trainer_results)} found):**\n"
                response += "```\n"
                response += f"{'Name':<15} {'Domain':<15} {'Experience':<12} {'Daily Rate':<12}\n"
                response += "-" * 60 + "\n"
                
                for result in trainer_results:
                    try:
                        row = result['row']
                        name = str(row.get('Name', 'Unknown'))[:14]
                        domain = str(row.get('Domain', 'Unknown'))[:14]
                        exp_val = row.get('Experience (yrs)', 0)
                        exp = f"{exp_val} yrs"
                        rate_val = row.get('Per Day Charges (₹)', 0)
                        rate = f"₹{rate_val}"
                        
                        response += f"{name:<15} {domain:<15} {exp:<12} {rate:<12}\n"
                    except Exception as e:
                        print(f"Error formatting trainer result: {e}")
                        continue
                
                response += "```\n\n"
            
            # Format session results
            if session_results:
                response += f"📅 **SESSIONS ({len(session_results)} found):**\n"
                response += "```\n"
                response += f"{'Topic':<20} {'Trainer':<15} {'Location':<12} {'Mode':<8}\n"
                response += "-" * 60 + "\n"
                
                for result in session_results:
                    try:
                        row = result['row']
                        topic = str(row.get('Topic', 'Unknown'))[:19]
                        trainer = str(row.get('Trainer Name', 'Unknown'))[:14]
                        location = str(row.get('Location', 'Unknown'))[:11]
                        mode = str(row.get('Mode', 'Unknown'))[:7]
                        
                        response += f"{topic:<20} {trainer:<15} {location:<12} {mode:<8}\n"
                    except Exception as e:
                        print(f"Error formatting session result: {e}")
                        continue
                
                response += "```\n"
            
            return response
            
        except Exception as e:
            print(f"Error in answer_question: {e}")
            return f"❌ Error processing your question: {str(e)}"
    
    def handle_count_question(self, question: str) -> str:
        """Handle counting questions like 'how many trainers'"""
        question_lower = question.lower()
        
        if 'trainer' in question_lower:
            total_trainers = len(self.trainer_df)
            
            # Check if asking about specific location
            if any(loc in question_lower for loc in ['tamilnadu', 'tamil nadu', 'trichy', 'chennai']):
                # Count sessions in Tamil Nadu locations (Trichy, Chennai)
                tn_sessions = self.session_df[
                    self.session_df['Location'].str.contains('Trichy|Chennai', case=False, na=False)
                ]
                unique_trainers = tn_sessions['Trainer Name'].nunique()
                return f"📊 **Tamil Nadu Trainers Count:**\n\n🧑‍🏫 **{unique_trainers} trainers** conduct sessions in Tamil Nadu (Trichy & Chennai)\n\n**Details:**\n```\nTrichy sessions: {len(tn_sessions[tn_sessions['Location'].str.contains('Trichy', case=False, na=False)])}\nChennai sessions: {len(tn_sessions[tn_sessions['Location'].str.contains('Chennai', case=False, na=False)])}\nTotal TN sessions: {len(tn_sessions)}\n```"
            
            return f"📊 **Total Trainers:** {total_trainers} trainers in the database"
        
        elif 'session' in question_lower:
            total_sessions = len(self.session_df)
            return f"📊 **Total Sessions:** {total_sessions} sessions in the database"
        
        return "❌ Please specify what you want to count (trainers or sessions)"
    
    def handle_location_question(self, question: str) -> str:
        """Handle location-based questions"""
        question_lower = question.lower()
        
        # Map location variations
        location_map = {
            'tamilnadu': ['Trichy', 'Chennai'],
            'tamil nadu': ['Trichy', 'Chennai'],
            'trichy': ['Trichy'],
            'chennai': ['Chennai'],
            'mumbai': ['Mumbai'],
            'bangalore': ['Bangalore'],
            'delhi': ['Delhi'],
            'pune': ['Pune'],
            'kolkata': ['Kolkata'],
            'hyderabad': ['Hyderabad'],
            'jaipur': ['Jaipur'],
            'ahmedabad': ['Ahmedabad']
        }
        
        target_locations = []
        location_name = ""
        
        for loc_key, loc_values in location_map.items():
            if loc_key in question_lower:
                target_locations = loc_values
                location_name = loc_key.title()
                break
        
        if not target_locations:
            return "❌ Location not recognized. Try: Tamil Nadu, Trichy, Chennai, Mumbai, Bangalore, Delhi, etc."
        
        # Find sessions in target locations
        location_sessions = self.session_df[
            self.session_df['Location'].str.contains('|'.join(target_locations), case=False, na=False)
        ]
        
        if location_sessions.empty:
            return f"❌ No sessions found in {location_name}"
        
        # Get unique trainers
        unique_trainers = location_sessions['Trainer Name'].unique()
        
        response = f"📊 **{location_name} Results:**\n\n"
        response += f"🧑‍🏫 **{len(unique_trainers)} trainers** conduct sessions in {location_name}\n\n"
        response += "**Trainers & Their Sessions:**\n```\n"
        
        for trainer in unique_trainers[:10]:  # Show top 10
            trainer_sessions = location_sessions[location_sessions['Trainer Name'] == trainer]
            topics = trainer_sessions['Topic'].unique()
            response += f"{trainer:<15} - {', '.join(topics[:2])}\n"  # Show first 2 topics
        
        response += "```\n\n"
        response += f"**Total Sessions in {location_name}:** {len(location_sessions)}"
        
        return response
    
    def handle_list_question(self, question: str) -> str:
        """Handle general listing questions"""
        question_lower = question.lower()
        
        if 'trainer' in question_lower:
            response = f"📊 **All Trainers ({len(self.trainer_df)}):**\n\n"
            response += "```\n"
            response += f"{'Name':<15} {'Domain':<15} {'Experience':<12} {'Daily Rate':<12}\n"
            response += "-" * 60 + "\n"
            
            for _, row in self.trainer_df.head(10).iterrows():  # Show first 10
                name = str(row.get('Name', 'Unknown'))[:14]
                domain = str(row.get('Domain', 'Unknown'))[:14]
                exp = f"{row.get('Experience (yrs)', 0)} yrs"
                rate = f"₹{row.get('Per Day Charges (₹)', 0)}"
                response += f"{name:<15} {domain:<15} {exp:<12} {rate:<12}\n"
            
            response += "```\n"
            if len(self.trainer_df) > 10:
                response += f"\n💡 Showing first 10 out of {len(self.trainer_df)} trainers"
            
            return response
        
        elif 'session' in question_lower:
            response = f"📊 **All Sessions ({len(self.session_df)}):**\n\n"
            response += "```\n"
            response += f"{'Topic':<20} {'Trainer':<15} {'Location':<12} {'Mode':<8}\n"
            response += "-" * 60 + "\n"
            
            for _, row in self.session_df.head(10).iterrows():  # Show first 10
                topic = str(row.get('Topic', 'Unknown'))[:19]
                trainer = str(row.get('Trainer Name', 'Unknown'))[:14]
                location = str(row.get('Location', 'Unknown'))[:11]
                mode = str(row.get('Mode', 'Unknown'))[:7]
                response += f"{topic:<20} {trainer:<15} {location:<12} {mode:<8}\n"
            
            response += "```\n"
            if len(self.session_df) > 10:
                response += f"\n💡 Showing first 10 out of {len(self.session_df)} sessions"
            
            return response
        
        return "❌ Please specify what you want to list (trainers or sessions)"

# Initialize the agent
agent = SimpleCSVAgent()

# FastAPI app
app = FastAPI(title="Simple CSV AI Agent", version="1.0.0")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main page"""
    return HTMLResponse("""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>🧠 AI Trainer Analytics Hub</title>
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
                min-height: 100vh;
                padding: 20px;
                overflow-x: hidden;
            }
            
            .main-container {
                max-width: 1400px;
                margin: 0 auto;
                display: grid;
                grid-template-columns: 350px 1fr;
                gap: 25px;
                height: calc(100vh - 40px);
            }
            
            .sidebar {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(20px);
                border-radius: 20px;
                padding: 25px;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
                overflow-y: auto;
            }
            
            .logo-section {
                text-align: center;
                margin-bottom: 30px;
                padding-bottom: 20px;
                border-bottom: 2px solid #f1f5f9;
            }
            
            .logo {
                font-size: 3rem;
                margin-bottom: 10px;
                background: linear-gradient(135deg, #667eea, #764ba2);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }
            
            .logo-text {
                font-size: 1.4rem;
                font-weight: 700;
                color: #1e293b;
                margin-bottom: 5px;
            }
            
            .logo-subtitle {
                color: #64748b;
                font-size: 0.9rem;
                font-weight: 500;
            }
            
            .stats-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 15px;
                margin-bottom: 25px;
            }
            
            .stat-card {
                background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
                padding: 20px;
                border-radius: 15px;
                text-align: center;
                border: 1px solid rgba(255, 255, 255, 0.3);
            }
            
            .stat-number {
                font-size: 1.8rem;
                font-weight: 700;
                color: #1e293b;
                margin-bottom: 5px;
            }
            
            .stat-label {
                color: #64748b;
                font-size: 0.8rem;
                font-weight: 500;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }
            
            .quick-actions {
                margin-bottom: 25px;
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
            
            .quick-btn {
                width: 100%;
                padding: 12px 15px;
                margin-bottom: 8px;
                background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                color: white;
                border: none;
                border-radius: 12px;
                cursor: pointer;
                font-size: 0.9rem;
                font-weight: 500;
                text-align: left;
                transition: all 0.3s ease;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .quick-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px rgba(16, 185, 129, 0.3);
            }
            
            .domain-filters {
                margin-bottom: 25px;
            }
            
            .domain-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 8px;
            }
            
            .domain-btn {
                padding: 10px 12px;
                background: rgba(102, 126, 234, 0.1);
                color: #667eea;
                border: 2px solid rgba(102, 126, 234, 0.2);
                border-radius: 10px;
                cursor: pointer;
                font-size: 0.8rem;
                font-weight: 500;
                text-align: center;
                transition: all 0.3s ease;
            }
            
            .domain-btn:hover, .domain-btn.active {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-color: transparent;
                transform: translateY(-1px);
            }
            
            .chat-section {
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(20px);
                border-radius: 20px;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
                display: flex;
                flex-direction: column;
                overflow: hidden;
            }
            
            .chat-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 25px 30px;
                text-align: center;
            }
            
            .chat-title {
                font-size: 1.8rem;
                font-weight: 700;
                margin-bottom: 8px;
            }
            
            .chat-subtitle {
                opacity: 0.9;
                font-size: 1rem;
                font-weight: 400;
            }
            
            .chat-messages {
                flex: 1;
                padding: 25px;
                overflow-y: auto;
                background: #fafbfc;
                max-height: calc(100vh - 300px);
            }
            
            .message {
                margin-bottom: 20px;
                animation: slideIn 0.3s ease-out;
            }
            
            @keyframes slideIn {
                from {
                    opacity: 0;
                    transform: translateY(10px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            .user-message {
                display: flex;
                justify-content: flex-end;
            }
            
            .user-bubble {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 15px 20px;
                border-radius: 20px 20px 5px 20px;
                max-width: 70%;
                font-weight: 500;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
            }
            
            .bot-message {
                display: flex;
                align-items: flex-start;
                gap: 12px;
            }
            
            .bot-avatar {
                width: 40px;
                height: 40px;
                background: linear-gradient(135deg, #10b981 0%, #059669 100%);
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                color: white;
                font-size: 1.2rem;
                flex-shrink: 0;
            }
            
            .bot-bubble {
                background: white;
                padding: 18px 22px;
                border-radius: 5px 20px 20px 20px;
                max-width: 85%;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
                border: 1px solid #e2e8f0;
                line-height: 1.6;
            }
            
            .bot-bubble pre {
                background: #f8fafc;
                padding: 15px;
                border-radius: 8px;
                overflow-x: auto;
                font-family: 'JetBrains Mono', 'Courier New', monospace;
                font-size: 0.85rem;
                margin: 10px 0;
                border-left: 4px solid #667eea;
            }
            
            .bot-bubble strong {
                color: #1e293b;
                font-weight: 600;
            }
            
            .input-section {
                padding: 25px 30px;
                background: white;
                border-top: 1px solid #e2e8f0;
            }
            
            .input-container {
                display: flex;
                gap: 15px;
                align-items: center;
                background: #f8fafc;
                padding: 8px;
                border-radius: 25px;
                border: 2px solid #e2e8f0;
                transition: all 0.3s ease;
            }
            
            .input-container:focus-within {
                border-color: #667eea;
                box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
            }
            
            .question-input {
                flex: 1;
                padding: 15px 20px;
                border: none;
                background: transparent;
                font-size: 1rem;
                outline: none;
                color: #1e293b;
            }
            
            .question-input::placeholder {
                color: #94a3b8;
            }
            
            .send-btn {
                padding: 12px 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 20px;
                cursor: pointer;
                font-weight: 600;
                transition: all 0.3s ease;
                display: flex;
                align-items: center;
                gap: 8px;
            }
            
            .send-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
            }
            
            .send-btn:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }
            
            .voice-btn {
                padding: 12px;
                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                color: white;
                border: none;
                border-radius: 50%;
                cursor: pointer;
                transition: all 0.3s ease;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            
            .voice-btn:hover {
                transform: scale(1.1);
                box-shadow: 0 8px 25px rgba(240, 147, 251, 0.4);
            }
            
            .typing-indicator {
                display: none;
                padding: 15px 20px;
                color: #64748b;
                font-style: italic;
                text-align: center;
            }
            
            .typing-indicator.show {
                display: block;
            }
            
            .typing-dots {
                display: inline-block;
                animation: typing 1.4s infinite;
            }
            
            @keyframes typing {
                0%, 60%, 100% { opacity: 0; }
                30% { opacity: 1; }
            }
            
            .welcome-message {
                text-align: center;
                padding: 40px 20px;
                color: #64748b;
            }
            
            .welcome-icon {
                font-size: 3rem;
                margin-bottom: 20px;
                background: linear-gradient(135deg, #667eea, #764ba2);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            
            .welcome-text {
                font-size: 1.1rem;
                font-weight: 500;
                margin-bottom: 10px;
                color: #1e293b;
            }
            
            .welcome-subtext {
                font-size: 0.9rem;
                color: #64748b;
            }
            
            /* Responsive Design */
            @media (max-width: 1024px) {
                .main-container {
                    grid-template-columns: 1fr;
                    gap: 20px;
                }
                
                .sidebar {
                    order: 2;
                }
                
                .stats-grid {
                    grid-template-columns: repeat(4, 1fr);
                }
                
                .domain-grid {
                    grid-template-columns: repeat(3, 1fr);
                }
            }
            
            @media (max-width: 768px) {
                body {
                    padding: 10px;
                }
                
                .main-container {
                    height: calc(100vh - 20px);
                }
                
                .stats-grid {
                    grid-template-columns: 1fr 1fr;
                }
                
                .domain-grid {
                    grid-template-columns: 1fr 1fr;
                }
                
                .chat-messages {
                    max-height: calc(100vh - 250px);
                }
            }
        </style>
    </head>
    <body>
        <div class="main-container">
            <!-- Sidebar -->
            <div class="sidebar">
                <div class="logo-section">
                    <div class="logo">🧠</div>
                    <div class="logo-text">AI Analytics Hub</div>
                    <div class="logo-subtitle">Intelligent Trainer Insights</div>
                </div>
                
                <div class="stats-grid" id="statsGrid">
                    <div class="stat-card">
                        <div class="stat-number" id="trainerCount">-</div>
                        <div class="stat-label">Trainers</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-number" id="sessionCount">-</div>
                        <div class="stat-label">Sessions</div>
                    </div>
                </div>
                
                <div class="quick-actions">
                    <div class="section-title">
                        <i class="fas fa-bolt"></i>
                        Quick Insights
                    </div>
                    <button class="quick-btn" onclick="askQuestion('Show me data science trainers')">
                        <i class="fas fa-chart-bar"></i>
                        Data Science Experts
                    </button>
                    <button class="quick-btn" onclick="askQuestion('Who can teach blockchain?')">
                        <i class="fas fa-link"></i>
                        Blockchain Specialists
                    </button>
                    <button class="quick-btn" onclick="askQuestion('DevOps trainers available')">
                        <i class="fas fa-cogs"></i>
                        DevOps Engineers
                    </button>
                    <button class="quick-btn" onclick="askQuestion('trainers in Mumbai')">
                        <i class="fas fa-map-marker-alt"></i>
                        Mumbai Trainers
                    </button>
                    <button class="quick-btn" onclick="askQuestion('online training sessions')">
                        <i class="fas fa-video"></i>
                        Online Sessions
                    </button>
                </div>
                
                <div class="domain-filters">
                    <div class="section-title">
                        <i class="fas fa-filter"></i>
                        Domain Filters
                    </div>
                    <div class="domain-grid">
                        <button class="domain-btn active" onclick="filterDomain('all')">All Domains</button>
                        <button class="domain-btn" onclick="filterDomain('data science')">Data Science</button>
                        <button class="domain-btn" onclick="filterDomain('blockchain')">Blockchain</button>
                        <button class="domain-btn" onclick="filterDomain('devops')">DevOps</button>
                        <button class="domain-btn" onclick="filterDomain('mobile')">Mobile Dev</button>
                        <button class="domain-btn" onclick="filterDomain('cloud')">Cloud</button>
                    </div>
                </div>
            </div>
            
            <!-- Chat Section -->
            <div class="chat-section">
                <div class="chat-header">
                    <div class="chat-title">AI Trainer Analytics</div>
                    <div class="chat-subtitle">Ask me anything about trainers, sessions, and expertise</div>
                </div>
                
                <div class="chat-messages" id="chatMessages">
                    <div class="welcome-message">
                        <div class="welcome-icon">🤖</div>
                        <div class="welcome-text">Welcome to AI Trainer Analytics Hub!</div>
                        <div class="welcome-subtext">I'm ready to help you discover insights about trainers and sessions. Try asking about specific domains, locations, or use the quick actions on the left.</div>
                    </div>
                </div>
                
                <div class="typing-indicator" id="typingIndicator">
                    <i class="fas fa-brain"></i> AI is analyzing your request<span class="typing-dots">...</span>
                </div>
                
                <div class="input-section">
                    <div class="input-container">
                        <input 
                            type="text" 
                            class="question-input" 
                            id="questionInput" 
                            placeholder="Ask about trainers, domains, locations, costs..."
                            onkeypress="handleKeyPress(event)"
                        >
                        <button class="voice-btn" onclick="startVoiceInput()" title="Voice Input">
                            <i class="fas fa-microphone"></i>
                        </button>
                        <button class="send-btn" id="sendBtn" onclick="sendQuestion()">
                            <i class="fas fa-paper-plane"></i>
                            Send
                        </button>
                    </div>
                </div>
            </div>
        </div>
        
        <script>
            let currentFilter = 'all';
            
            // Initialize the app
            async function initApp() {
                await loadStats();
                addWelcomeMessage();
            }
            
            // Load statistics
            async function loadStats() {
                try {
                    const response = await fetch('/health');
                    const data = await response.json();
                    
                    document.getElementById('trainerCount').textContent = data.trainers_loaded || 0;
                    document.getElementById('sessionCount').textContent = data.sessions_loaded || 0;
                } catch (error) {
                    console.error('Error loading stats:', error);
                }
            }
            
            // Add welcome message
            function addWelcomeMessage() {
                const welcomeMsg = `
                    <div class="bot-message">
                        <div class="bot-avatar">
                            <i class="fas fa-robot"></i>
                        </div>
                        <div class="bot-bubble">
                            <strong>🎯 Ready to explore your trainer data!</strong><br><br>
                            I can help you find:<br>
                            • Trainers by domain or expertise<br>
                            • Session details and locations<br>
                            • Cost analysis and comparisons<br>
                            • Geographic distribution<br><br>
                            Try the quick actions on the left or ask me anything!
                        </div>
                    </div>
                `;
                
                setTimeout(() => {
                    document.getElementById('chatMessages').innerHTML = welcomeMsg;
                }, 500);
            }
            
            // Filter by domain
            function filterDomain(domain) {
                // Update active button
                document.querySelectorAll('.domain-btn').forEach(btn => {
                    btn.classList.remove('active');
                });
                event.target.classList.add('active');
                
                currentFilter = domain;
                
                if (domain !== 'all') {
                    askQuestion(`Show me ${domain} trainers and sessions`);
                }
            }
            
            // Add message to chat
            function addMessage(message, isUser = false) {
                const chatMessages = document.getElementById('chatMessages');
                const messageDiv = document.createElement('div');
                
                if (isUser) {
                    messageDiv.innerHTML = `
                        <div class="user-message">
                            <div class="user-bubble">${message}</div>
                        </div>
                    `;
                } else {
                    const formattedMessage = message
                        .replace(/\\n/g, '<br>')
                        .replace(/```([\\s\\S]*?)```/g, '<pre>$1</pre>')
                        .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
                        .replace(/📊|👨‍🏫|📅|🎯|💡|❌|✅/g, '<span style="font-size: 1.2em;">$&</span>');
                    
                    messageDiv.innerHTML = `
                        <div class="bot-message">
                            <div class="bot-avatar">
                                <i class="fas fa-brain"></i>
                            </div>
                            <div class="bot-bubble">${formattedMessage}</div>
                        </div>
                    `;
                }
                
                chatMessages.appendChild(messageDiv);
                chatMessages.scrollTop = chatMessages.scrollHeight;
            }
            
            // Ask predefined question
            function askQuestion(question) {
                document.getElementById('questionInput').value = question;
                sendQuestion();
            }
            
            // Handle Enter key
            function handleKeyPress(event) {
                if (event.key === 'Enter' && !event.shiftKey) {
                    event.preventDefault();
                    sendQuestion();
                }
            }
            
            // Voice input (placeholder)
            function startVoiceInput() {
                alert('Voice input feature coming soon! 🎤');
            }
            
            // Send question
            async function sendQuestion() {
                const input = document.getElementById('questionInput');
                const sendBtn = document.getElementById('sendBtn');
                const typingIndicator = document.getElementById('typingIndicator');
                
                const question = input.value.trim();
                if (!question) return;
                
                // Add user message
                addMessage(question, true);
                input.value = '';
                
                // Show typing indicator
                sendBtn.disabled = true;
                typingIndicator.classList.add('show');
                
                try {
                    const response = await fetch('/ask', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ question: question })
                    });
                    
                    const data = await response.json();
                    
                    // Simulate thinking time for better UX
                    setTimeout(() => {
                        if (data && data.answer) {
                            addMessage(data.answer);
                        } else {
                            addMessage('❌ Sorry, I couldn\\'t process your request. Please try again.');
                        }
                        
                        sendBtn.disabled = false;
                        typingIndicator.classList.remove('show');
                    }, 800);
                    
                } catch (error) {
                    setTimeout(() => {
                        addMessage(`❌ Connection error: ${error.message}`);
                        sendBtn.disabled = false;
                        typingIndicator.classList.remove('show');
                    }, 800);
                }
            }
            
            // Initialize when page loads
            window.addEventListener('load', initApp);
        </script>
    </body>
    </html>
    """)

@app.post("/ask")
async def ask_question(request: Dict[str, str]):
    """Answer questions about CSV data"""
    question = request.get("question", "").strip()
    
    if not question:
        raise HTTPException(status_code=400, detail="No question provided")
    
    try:
        answer = agent.answer_question(question)
        return {"question": question, "answer": answer, "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "trainers_loaded": len(agent.trainer_df),
        "sessions_loaded": len(agent.session_df)
    }

if __name__ == "__main__":
    print("🚀 Starting Simple CSV AI Agent...")
    print("📊 Data loaded successfully!")
    print("🌐 Access at: http://localhost:8004")
    
    uvicorn.run(app, host="0.0.0.0", port=8004, log_level="error")