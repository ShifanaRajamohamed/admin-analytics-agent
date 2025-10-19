"""
Admin Analytics Agent - Help to find your mentor
"""

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from typing import Dict, List, Any, Optional
import uvicorn
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class AdminAIAgent:
    def __init__(self):
        self.trainer_df = pd.read_csv('trainer_details.csv')
        self.session_df = pd.read_csv('trainer_session_details.csv')
        print(f"✅ Loaded {len(self.trainer_df)} trainers and {len(self.session_df)} sessions")
        
        # Initialize semantic model
        print("🧠 Loading semantic model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')  # Lightweight semantic model
        print("✅ Semantic model ready!")
        
        self.discover_data_patterns()
    
    def discover_data_patterns(self):
        """Dynamically discover data structure"""
        self.data_schema = {}
        
        if not self.trainer_df.empty:
            self.data_schema['trainers'] = {
                'columns': list(self.trainer_df.columns),
                'unique_values': {col: list(self.trainer_df[col].dropna().unique()) 
                                for col in self.trainer_df.columns}
            }
        
        if not self.session_df.empty:
            self.data_schema['sessions'] = {
                'columns': list(self.session_df.columns),
                'unique_values': {col: list(self.session_df[col].dropna().unique()) 
                                for col in self.session_df.columns}
            }
    
    def understand_question(self, question: str) -> Dict[str, Any]:
        """AI-powered intent understanding using embeddings - handles ALL question types"""
        question_lower = question.lower().strip()
        intent = {
            'action': 'find', 
            'target': 'both', 
            'filters': {}, 
            'cross_reference': False, 
            'specific_trainer': None,
            'question_type': 'general',
            'comparison': False,
            'aggregation': None
        }
        
        # Detect question types
        if any(word in question_lower for word in ['compare', 'vs', 'versus', 'difference', 'better']):
            intent['question_type'] = 'comparison'
        elif any(word in question_lower for word in ['average', 'avg', 'mean', 'highest', 'lowest', 'most', 'least']):
            intent['question_type'] = 'aggregation'
            if any(word in question_lower for word in ['average', 'avg', 'mean']):
                intent['aggregation'] = 'average'
            elif any(word in question_lower for word in ['highest', 'most', 'maximum', 'max']):
                intent['aggregation'] = 'max'
            elif any(word in question_lower for word in ['lowest', 'least', 'minimum', 'min']):
                intent['aggregation'] = 'min'
        elif any(word in question_lower for word in ['summary', 'overview', 'statistics', 'stats']):
            intent['question_type'] = 'summary'
        
        # Check for specific trainer name queries
        trainer_names = self.trainer_df['Name'].str.lower().tolist()
        for trainer_name in trainer_names:
            if trainer_name in question_lower:
                intent['specific_trainer'] = trainer_name
                intent['target'] = 'sessions'
                break
        
        # Detect action with more variations
        if any(word in question_lower for word in ['how many', 'count', 'total', 'number of']):
            intent['action'] = 'count'
        elif any(word in question_lower for word in ['show', 'list', 'give', 'display', 'where', 'from', 'find', 'get']):
            intent['action'] = 'list'
        elif any(word in question_lower for word in ['what', 'which', 'who']):
            intent['action'] = 'list'
        
        # Detect target with more variations
        if any(word in question_lower for word in ['trainer', 'trainers', 'person', 'people', 'instructor', 'teacher']) and not intent['specific_trainer']:
            intent['target'] = 'trainers'
        elif any(word in question_lower for word in ['session', 'class', 'program', 'course', 'training']):
            intent['target'] = 'sessions'
        
        # Detect cross-reference needs
        trainer_terms = any(word in question_lower for word in ['trainer', 'trainers', 'instructor'])
        session_terms = any(word in question_lower for word in ['offline', 'online', 'class', 'classes', 'session', 'take', 'conduct', 'teach'])
        if trainer_terms and session_terms:
            intent['cross_reference'] = True
        
        # Handle specific trainer queries
        if intent['specific_trainer']:
            actual_name = self.trainer_df[self.trainer_df['Name'].str.lower() == intent['specific_trainer']]['Name'].iloc[0]
            intent['filters'] = {
                'matches': {
                    'sessions': {
                        'Trainer Name': [actual_name]
                    }
                }
            }
            return intent
        
        # Enhanced semantic matching
        all_texts = []
        mapping = []
        
        for dataset_name, schema in self.data_schema.items():
            for column in schema['columns']:
                all_texts.append(column)
                mapping.append((dataset_name, column, None))
                
                for value in schema['unique_values'][column][:50]:  # Increased limit
                    if isinstance(value, str) and len(str(value)) > 1:
                        all_texts.append(value)
                        mapping.append((dataset_name, column, value))
        
        # Compute embeddings
        question_emb = self.model.encode([question_lower])
        text_embs = self.model.encode(all_texts)
        sims = cosine_similarity(question_emb, text_embs)[0]
        
        # Adaptive threshold based on action type
        threshold = 0.4 if intent['action'] == 'count' else 0.5
        top_indices = [i for i in sims.argsort()[-15:][::-1] if sims[i] > threshold]
        
        # Enhanced location handling
        location_keywords = ['kolkata', 'mumbai', 'chennai', 'bangalore', 'delhi', 'pune', 'hyderabad', 'jaipur', 'ahmedabad', 'trichy', 'tamil nadu', 'tamilnadu']
        for keyword in location_keywords:
            if keyword in question_lower:
                locations = []
                if keyword in ['tamil nadu', 'tamilnadu']:
                    locations = ['Chennai', 'Trichy']
                else:
                    for dataset_name, schema in self.data_schema.items():
                        if 'Location' in schema['unique_values']:
                            for location in schema['unique_values']['Location']:
                                if isinstance(location, str) and location.lower() == keyword:
                                    locations = [location]
                                    break
                
                if locations:
                    if 'matches' not in intent['filters']:
                        intent['filters']['matches'] = {}
                    if 'sessions' not in intent['filters']['matches']:
                        intent['filters']['matches']['sessions'] = {}
                    intent['filters']['matches']['sessions']['Location'] = locations
                    return intent
        
        # Enhanced topic matching for specific technologies/subjects
        topic_keywords = ['azure', 'docker', 'k8s', 'python', 'javascript', 'react', 'sql', 'aws', 'ml', 'power bi', 'tableau', 'fundamentals']
        for keyword in topic_keywords:
            if keyword in question_lower:
                matching_topics = []
                for topic in self.data_schema['sessions']['unique_values'].get('Topic', []):
                    if isinstance(topic, str) and keyword.lower() in topic.lower():
                        matching_topics.append(topic)
                
                if matching_topics:
                    if 'matches' not in intent['filters']:
                        intent['filters']['matches'] = {}
                    if 'sessions' not in intent['filters']['matches']:
                        intent['filters']['matches']['sessions'] = {}
                    intent['filters']['matches']['sessions']['Topic'] = matching_topics
                    return intent
        
        # Enhanced semantic matching with better filtering
        for idx in top_indices:
            dataset_name, column, value = mapping[idx]
            if value:
                # Skip location for semantic matching (handled above)
                if column == 'Location':
                    continue
                    
                if 'matches' not in intent['filters']:
                    intent['filters']['matches'] = {}
                if dataset_name not in intent['filters']['matches']:
                    intent['filters']['matches'][dataset_name] = {}
                if column not in intent['filters']['matches'][dataset_name]:
                    intent['filters']['matches'][dataset_name][column] = []
                
                if value not in intent['filters']['matches'][dataset_name][column]:
                    intent['filters']['matches'][dataset_name][column].append(value)
        
        return intent
    
    def execute_query(self, intent: Dict[str, Any]) -> str:
        """Execute query based on intent"""
        
        if intent['action'] == 'count':
            return self.count_data(intent)
        else:
            return self.search_data(intent)
    

    
    def count_data(self, intent: Dict[str, Any]) -> str:
        """Count data dynamically with semantic understanding"""
        
        if intent['target'] == 'trainers':
            # Handle cross-reference queries (trainers who can take specific type of classes)
            if intent['cross_reference'] and 'matches' in intent['filters']:
                trainer_names = set()
                
                # Get trainers from session filters
                if 'sessions' in intent['filters']['matches']:
                    session_df = self.session_df.copy()
                    session_df = self.apply_filters(session_df, intent['filters'], 'sessions')
                    trainer_names.update(session_df['Trainer Name'].unique())
                
                # Filter by trainer criteria if any
                if 'trainers' in intent['filters']['matches']:
                    trainer_df = self.trainer_df.copy()
                    trainer_df = self.apply_filters(trainer_df, intent['filters'], 'trainers')
                    if trainer_names:
                        # Intersection of both criteria
                        trainer_names = trainer_names.intersection(set(trainer_df['Name'].unique()))
                    else:
                        trainer_names = set(trainer_df['Name'].unique())
                
                # Get final trainer details
                final_trainers = self.trainer_df[self.trainer_df['Name'].isin(trainer_names)]
                
                if len(final_trainers) == 0:
                    return "❌ No trainers found matching your criteria"
                
                response = f"📊 **{len(final_trainers)} trainers** can handle your requirements\n\n"
                response += "**Trainer Details:**\n```\n"
                response += f"{'Name':<15} {'Domain':<15} {'Experience':<12} {'Rate':<10}\n"
                response += "-" * 55 + "\n"
                
                for _, row in final_trainers.iterrows():
                    name = str(row['Name'])[:14]
                    domain = str(row['Domain'])[:14]
                    exp = f"{row['Experience (yrs)']}y"
                    rate = f"₹{row['Per Day Charges (₹)']}"
                    response += f"{name:<15} {domain:<15} {exp:<12} {rate:<10}\n"
                
                response += "```"
                return response
            
            # Regular trainer filtering
            df = self.trainer_df.copy()
            df = self.apply_filters(df, intent['filters'], 'trainers')
            
            # Special handling for location-based trainer counting
            if 'matches' in intent['filters'] and 'sessions' in intent['filters']['matches']:
                session_filters = intent['filters']['matches']['sessions']
                if 'Location' in session_filters:
                    locations = session_filters['Location']
                    
                    # Handle Tamil Nadu special case
                    if any(loc.lower() in ['tamil nadu', 'tamilnadu'] for loc in locations):
                        locations = ['Chennai', 'Trichy']
                    
                    session_trainers = self.session_df[self.session_df['Location'].isin(locations)]
                    unique_trainers = session_trainers['Trainer Name'].nunique()
                    
                    location_name = locations[0] if len(locations) == 1 else ', '.join(locations)
                    response = f"📊 **{unique_trainers} trainers** conduct sessions in {location_name}\n\n"
                    response += "**Trainers & Their Sessions:**\n```\n"
                    
                    for trainer in session_trainers['Trainer Name'].unique()[:10]:
                        trainer_sessions = session_trainers[session_trainers['Trainer Name'] == trainer]
                        topics = trainer_sessions['Topic'].unique()
                        response += f"{trainer:<15} - {', '.join(topics[:2])}\n"
                    
                    response += f"\nTotal Sessions in {location_name}: {len(session_trainers)}"
                    response += "```"
                    return response
            
            return f"📊 **{len(df)} trainers** match your criteria"
        
        elif intent['target'] == 'sessions':
            df = self.session_df.copy()
            df = self.apply_filters(df, intent['filters'], 'sessions')
            return f"📊 **{len(df)} sessions** match your criteria"
        
        return "❌ Could not determine what to count"
    
    def search_data(self, intent: Dict[str, Any]) -> str:
        """Search data dynamically"""
        
        # Handle specific trainer queries
        if intent.get('specific_trainer'):
            trainer_name = intent['filters']['matches']['sessions']['Trainer Name'][0]
            sessions = self.session_df[self.session_df['Trainer Name'] == trainer_name]
            
            if sessions.empty:
                return f"❌ **{trainer_name}** has no recorded sessions in the database."
            
            locations = sessions['Location'].unique()
            response = f"📍 **{trainer_name}** conducts sessions in: **{', '.join(locations)}**\n\n"
            response += "**Session Details:**\n```\n"
            response += f"{'Topic':<18} {'Location':<12} {'Mode':<8} {'Date':<12}\n"
            response += "-" * 55 + "\n"
            
            for _, row in sessions.iterrows():
                topic = str(row['Topic'])[:17]
                location = str(row['Location'])[:11]
                mode = str(row['Mode'])[:7]
                date = str(row['Session Date'])[:11]
                response += f"{topic:<18} {location:<12} {mode:<8} {date:<12}\n"
            
            response += "```"
            return response
        
        # Regular search logic
        results = []
        
        # Check if this is a session-based trainer query (location or topic)
        is_session_based_query = ('matches' in intent['filters'] and 
                                 'sessions' in intent['filters']['matches'])
        
        if intent['target'] in ['trainers', 'both']:
            if is_session_based_query:
                # For session-based queries, only show trainers who have matching sessions
                session_df = self.session_df.copy()
                session_df = self.apply_filters(session_df, intent['filters'], 'sessions')
                trainer_names = session_df['Trainer Name'].unique()
                trainer_df = self.trainer_df[self.trainer_df['Name'].isin(trainer_names)]
            else:
                trainer_df = self.trainer_df.copy()
                trainer_df = self.apply_filters(trainer_df, intent['filters'], 'trainers')
            
            if not trainer_df.empty:
                results.append(('trainers', trainer_df))
        
        if intent['target'] in ['sessions', 'both']:
            session_df = self.session_df.copy()
            session_df = self.apply_filters(session_df, intent['filters'], 'sessions')
            if not session_df.empty:
                results.append(('sessions', session_df))
        
        if not results:
            return "❌ No results found. Try asking about specific domains, locations, or trainers."
        
        return self.format_results(results)
    
    def apply_filters(self, df: pd.DataFrame, filters: Dict[str, Any], dataset_type: str) -> pd.DataFrame:
        """Apply filters dynamically with semantic understanding"""
        
        if 'matches' not in filters or dataset_type not in filters['matches']:
            return df
        
        for column, values in filters['matches'][dataset_type].items():
            if column in df.columns:
                # Handle special semantic cases
                if column == 'Topic' and any('docker' in str(v).lower() or 'k8' in str(v).lower() for v in values):
                    # For Docker/K8s topics, use contains matching
                    df = df[df[column].str.contains('Docker|K8', case=False, na=False)]
                elif column == 'Domain' and any('ml' in str(v).lower() or 'ai' in str(v).lower() for v in values):
                    # For ML/AI domains, use contains matching
                    df = df[df[column].str.contains('ML|AI|Data Science', case=False, na=False)]
                elif column == 'Location':
                    # For locations, use exact matching only - no broad matching
                    df = df[df[column].isin(values)]
                else:
                    # Regular exact matching
                    df = df[df[column].isin(values)]
        
        return df
    
    def format_results(self, results: List) -> str:
        """Format results dynamically"""
        
        response = "📊 **Results:**\n\n"
        
        for result_type, df in results:
            if result_type == 'trainers':
                response += f"🧑‍🏫 **TRAINERS ({len(df)}):**\n```\n"
                response += f"{'Name':<15} {'Domain':<15} {'Experience':<12} {'Rate':<10}\n"
                response += "-" * 55 + "\n"
                
                for _, row in df.head(5).iterrows():
                    name = str(row['Name'])[:14]
                    domain = str(row['Domain'])[:14]
                    exp = f"{row['Experience (yrs)']}y"
                    rate = f"₹{row['Per Day Charges (₹)']}"
                    response += f"{name:<15} {domain:<15} {exp:<12} {rate:<10}\n"
                
                response += "```\n\n"
            
            elif result_type == 'sessions':
                response += f"📅 **SESSIONS ({len(df)}):**\n```\n"
                response += f"{'Topic':<18} {'Trainer':<15} {'Location':<10} {'Mode':<8}\n"
                response += "-" * 55 + "\n"
                
                for _, row in df.head(5).iterrows():
                    topic = str(row['Topic'])[:17]
                    trainer = str(row['Trainer Name'])[:14]
                    location = str(row['Location'])[:9]
                    mode = str(row['Mode'])[:7]
                    response += f"{topic:<18} {trainer:<15} {location:<10} {mode:<8}\n"
                
                response += "```\n\n"
        
        return response.strip()
    
    def format_sessions(self, sessions_df, title="Sessions"):
        """Format session results"""
        response = f"📊 **{title} Results:**\n\n"
        response += f"📅 **SESSIONS ({len(sessions_df)}):**\n```\n"
        response += f"{'Topic':<18} {'Trainer':<15} {'Location':<10} {'Mode':<8}\n"
        response += "-" * 55 + "\n"
        
        for _, row in sessions_df.head(10).iterrows():
            topic = str(row['Topic'])[:17]
            trainer = str(row['Trainer Name'])[:14]
            location = str(row['Location'])[:9]
            mode = str(row['Mode'])[:7]
            response += f"{topic:<18} {trainer:<15} {location:<10} {mode:<8}\n"
        
        response += "```"
        return response
    
    def answer_question(self, question: str) -> str:
        """Main AI method"""
        print(f"🧠 AI Processing: {question}")
        
        if not question.strip():
            return "❌ Please ask a question."
        
        # Handle greetings
        if question.lower().strip() in ['hello', 'hi', 'hey']:
            return f"👋 Hello! I can analyze your data with {len(self.trainer_df)} trainers and {len(self.session_df)} sessions. Ask me anything!"
        
        # Understand question using AI
        intent = self.understand_question(question)
        print(f"🎯 Intent: {intent}")
        
        # Execute query
        result = self.execute_query(intent)
        return result

# Initialize agent
agent = AdminAIAgent()

# FastAPI app
app = FastAPI(title="Admin Analytics Agent")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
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
                padding: 0;
                box-sizing: border-box;
            }

            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background-color: #f7f7f8;
                height: 100vh;
                display: flex;
                margin: 0;
                overflow: hidden;
            }

            /* Sidebar Styles */
            .sidebar {
                width: 280px;
                background: white;
                border-right: 1px solid #e5e5e5;
                display: flex;
                flex-direction: column;
                transition: width 0.3s ease, transform 0.3s ease;
                position: relative;
                z-index: 1000;
                box-shadow: 2px 0 4px rgba(0,0,0,0.1);
            }

            .sidebar.collapsed {
                width: 60px;
            }

            .sidebar-header {
                padding: 1rem;
                border-bottom: 1px solid #e5e5e5;
                display: flex;
                align-items: center;
                justify-content: space-between;
                min-height: 60px;
            }

            .sidebar-header h2 {
                color: #333;
                font-size: 1.25rem;
                font-weight: 600;
                margin: 0;
                white-space: nowrap;
                overflow: hidden;
                transition: opacity 0.3s ease;
            }

            .sidebar.collapsed .sidebar-header h2 {
                opacity: 0;
            }

            .sidebar-toggle {
                background: none;
                border: none;
                cursor: pointer;
                padding: 0.5rem;
                border-radius: 0.375rem;
                transition: background-color 0.2s;
                display: flex;
                flex-direction: column;
                gap: 3px;
                width: 24px;
                height: 24px;
                justify-content: center;
                align-items: center;
            }

            .sidebar-toggle:hover {
                background: #f1f3f4;
            }

            .hamburger {
                width: 16px;
                height: 2px;
                background: #333;
                transition: all 0.3s ease;
                border-radius: 1px;
            }

            .sidebar-content {
                flex: 1;
                overflow-y: auto;
                padding: 1rem 0;
            }

            .user-section {
                padding: 0 1rem 1rem 1rem;
                border-bottom: 1px solid #e5e5e5;
                margin-bottom: 1rem;
            }

            .user-info {
                display: flex;
                align-items: center;
                gap: 0.75rem;
            }

            .user-avatar {
                width: 40px;
                height: 40px;
                border-radius: 50%;
                background: #10a37f;
                color: white;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 600;
                font-size: 1rem;
                flex-shrink: 0;
            }

            .user-name {
                font-weight: 500;
                color: #333;
                white-space: nowrap;
                overflow: hidden;
                transition: opacity 0.3s ease;
            }

            .sidebar.collapsed .user-name {
                opacity: 0;
            }

            .sidebar-nav {
                display: flex;
                flex-direction: column;
                gap: 1rem;
            }

            .nav-section {
                padding: 0 1rem;
            }

            .nav-section h3 {
                color: #666;
                font-size: 0.75rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                margin: 0 0 0.5rem 0;
                white-space: nowrap;
                overflow: hidden;
                transition: opacity 0.3s ease;
            }

            .sidebar.collapsed .nav-section h3 {
                opacity: 0;
            }

            .nav-buttons {
                display: flex;
                flex-direction: column;
                gap: 0.25rem;
            }

            .nav-btn {
                display: flex;
                align-items: center;
                gap: 0.75rem;
                padding: 0.75rem;
                background: none;
                border: none;
                border-radius: 0.5rem;
                cursor: pointer;
                transition: background-color 0.2s;
                font-size: 0.875rem;
                color: #333;
                text-align: left;
                width: 100%;
            }

            .nav-btn:hover {
                background: #f1f3f4;
            }

            .nav-icon {
                font-size: 1rem;
                flex-shrink: 0;
                width: 20px;
                text-align: center;
            }

            .nav-text {
                white-space: nowrap;
                overflow: hidden;
                transition: opacity 0.3s ease;
            }

            .sidebar.collapsed .nav-text {
                opacity: 0;
            }

            .stats-section {
                background: #f8f9fa;
                margin: 0 1rem;
                padding: 1rem;
                border-radius: 0.5rem;
                margin-bottom: 1rem;
            }

            .stats-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 0.5rem;
                margin-top: 0.5rem;
            }

            .stat-item {
                text-align: center;
                padding: 0.5rem;
                background: white;
                border-radius: 0.375rem;
                border: 1px solid #e5e5e5;
            }

            .stat-number {
                font-size: 1.25rem;
                font-weight: 600;
                color: #10a37f;
            }

            .stat-label {
                font-size: 0.75rem;
                color: #666;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }

            /* Main Content Area */
            .main-content {
                flex: 1;
                display: flex;
                flex-direction: column;
                transition: margin-left 0.3s ease;
                min-width: 0;
            }

            .main-content.sidebar-collapsed {
                margin-left: 0;
            }

            .header {
                background: white;
                border-bottom: 1px solid #e5e5e5;
                padding: 1rem 2rem;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            }

            .header-content {
                display: flex;
                align-items: center;
                gap: 1rem;
            }

            .mobile-menu-btn {
                display: none;
                background: none;
                border: none;
                cursor: pointer;
                padding: 0.5rem;
                border-radius: 0.375rem;
                transition: background-color 0.2s;
                flex-direction: column;
                gap: 3px;
                width: 24px;
                height: 24px;
                justify-content: center;
                align-items: center;
            }

            .mobile-menu-btn:hover {
                background: #f1f3f4;
            }

            .header-title h1 {
                color: #333;
                font-size: 1.5rem;
                font-weight: 600;
                margin: 0;
            }

            .header-title p {
                color: #666;
                margin: 0.25rem 0 0 0;
                font-size: 0.875rem;
            }

            .chat-container {
                flex: 1;
                display: flex;
                flex-direction: column;
                max-width: 90vw;
                margin: 0 auto;
                width: 100%;
                padding: 0 1rem;
                height: 0;
            }

            .messages {
                flex: 1;
                overflow-y: auto;
                padding: 2rem 0;
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
                min-height: 0;
            }

            .message {
                display: flex;
                gap: 0.75rem;
                max-width: 100%;
            }

            .message.user {
                flex-direction: row-reverse;
            }

            .message-avatar {
                width: 32px;
                height: 32px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 600;
                font-size: 0.875rem;
                flex-shrink: 0;
            }

            .message.user .message-avatar {
                background: #10a37f;
                color: white;
            }

            .message.assistant .message-avatar {
                background: #ab68ff;
                color: white;
            }

            .message-content {
                background: white;
                border-radius: 1rem;
                padding: 1rem 1.25rem;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                max-width: 90%;
                width: 100%;
            }

            .message.user .message-content {
                background: #10a37f;
                color: white;
            }

            .message-content pre {
                background: #f8f9fa;
                padding: 10px;
                border-radius: 5px;
                overflow-x: auto;
                font-family: 'Courier New', monospace;
                font-size: 12px;
                margin: 10px 0;
                border-left: 4px solid #10a37f;
            }

            .input-container {
                background: white;
                border-top: 1px solid #e5e5e5;
                padding: 1rem 2rem;
            }

            .input-form {
                display: flex;
                gap: 0.75rem;
                max-width: 800px;
                margin: 0 auto;
            }

            .input-field {
                flex: 1;
                padding: 0.75rem 1rem;
                border: 1px solid #d1d5db;
                border-radius: 0.5rem;
                font-size: 1rem;
                outline: none;
                transition: border-color 0.2s;
            }

            .input-field:focus {
                border-color: #10a37f;
                box-shadow: 0 0 0 3px rgba(16, 163, 127, 0.1);
            }

            .input-field:hover {
                border-color: #9ca3af;
            }

            .send-btn {
                padding: 0.75rem 1.5rem;
                background: #10a37f;
                color: white;
                border: none;
                border-radius: 0.5rem;
                font-weight: 500;
                cursor: pointer;
                transition: background-color 0.2s;
            }

            .send-btn:hover:not(:disabled) {
                background: #0d8f6f;
            }

            .send-btn:disabled {
                background: #9ca3af;
                cursor: not-allowed;
            }

            .loading {
                display: flex;
                align-items: center;
                gap: 0.5rem;
                color: #6b7280;
                font-style: italic;
            }

            .loading::after {
                content: '';
                width: 16px;
                height: 16px;
                border: 2px solid #e5e7eb;
                border-top: 2px solid #6b7280;
                border-radius: 50%;
                animation: spin 1s linear infinite;
            }

            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }

            /* Mobile Responsive Styles */
            @media (max-width: 768px) {
                .sidebar {
                    position: fixed;
                    left: 0;
                    top: 0;
                    height: 100vh;
                    z-index: 1001;
                    transform: translateX(-100%);
                    width: 280px;
                    transition: transform 0.3s ease;
                }
                
                .sidebar.mobile-open {
                    transform: translateX(0);
                }
                
                .sidebar.collapsed {
                    transform: translateX(-100%);
                    width: 280px;
                }
                
                .main-content {
                    width: 100%;
                    margin-left: 0;
                }
                
                .mobile-menu-btn {
                    display: flex;
                }
                
                .sidebar-toggle {
                    display: none;
                }
                
                .header {
                    padding: 1rem;
                }
                
                .input-container {
                    padding: 1rem;
                }
                
                .message-content {
                    max-width: 85%;
                }
                
                .input-form {
                    flex-direction: column;
                }
                
                .send-btn {
                    align-self: flex-end;
                    width: auto;
                }
                
                .chat-container {
                    max-width: 100%;
                    padding: 0 0.5rem;
                }
            }

            /* Overlay for mobile sidebar */
            .sidebar-overlay {
                display: none;
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(0, 0, 0, 0.5);
                z-index: 1000;
            }

            @media (max-width: 768px) {
                .sidebar-overlay.active {
                    display: block;
                }
            }
        </style>
    </head>
    <body>
        <!-- Sidebar Overlay for Mobile -->
        <div class="sidebar-overlay" id="sidebarOverlay" onclick="closeMobileSidebar()"></div>

        <!-- Left Sidebar Menu -->
        <div class="sidebar" id="sidebar">
            <div class="sidebar-header">
                <h2>Admin Analytics Agent</h2>
                <button class="sidebar-toggle" id="sidebarToggle" onclick="toggleSidebar()">
                    <span class="hamburger"></span>
                    <span class="hamburger"></span>
                    <span class="hamburger"></span>
                </button>
            </div>
            
            <div class="sidebar-content">
                <div class="user-section">
                    <div class="user-info">
                        <div class="user-avatar">🧠</div>
                        <span class="user-name">Find your Mentors</span>
                    </div>
                </div>
                
                <div class="stats-section">
                    <h3>Data Overview</h3>
                    <div class="stats-grid">
                        <div class="stat-item">
                            <div class="stat-number">40</div>
                            <div class="stat-label">Trainers</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-number">40</div>
                            <div class="stat-label">Sessions</div>
                        </div>
                    </div>
                </div>
                
                <nav class="sidebar-nav">
                    <div class="nav-section">
                        <h3>Quick Actions</h3>
                        <div class="nav-buttons">
                            <button class="nav-btn" onclick="askSuggestion('Show me blockchain trainers')">
                                <span class="nav-icon">🔗</span>
                                <span class="nav-text">Blockchain Experts</span>
                            </button>
                            <button class="nav-btn" onclick="askSuggestion('How many ML trainers can take offline classes?')">
                                <span class="nav-icon">🤖</span>
                                <span class="nav-text">ML Offline Classes</span>
                            </button>
                            <button class="nav-btn" onclick="askSuggestion('List trainers from Tamil Nadu')">
                                <span class="nav-icon">📍</span>
                                <span class="nav-text">Tamil Nadu Trainers</span>
                            </button>
                            <button class="nav-btn" onclick="askSuggestion('Show DevOps sessions in Mumbai')">
                                <span class="nav-icon">⚙️</span>
                                <span class="nav-text">DevOps Mumbai</span>
                            </button>
                        </div>
                    </div>
                    
                    <div class="nav-section">
                        <h3>Session</h3>
                        <div class="nav-buttons">
                            <button class="nav-btn" onclick="clearConversation()">
                                <span class="nav-icon">🗑</span>
                                <span class="nav-text">Clear History</span>
                            </button>
                        </div>
                    </div>
                </nav>
            </div>
        </div>

        <!-- Main Content Area -->
        <div class="main-content" id="mainContent">
            <div class="header">
                <div class="header-content">
                    <button class="mobile-menu-btn" id="mobileMenuBtn" onclick="toggleSidebar()">
                        <span class="hamburger"></span>
                        <span class="hamburger"></span>
                        <span class="hamburger"></span>
                    </button>
                    <div class="header-title">
                        <h1>Admin Analytics Agent</h1>
                        <p>check your personlize trainer details here</p>
                    </div>
                </div>
            </div>

            <div class="chat-container">
                <div class="messages" id="messages">
                    <div class="message assistant">
                        <div class="message-avatar">AI</div>
                        <div class="message-content">
                            <p><strong>🧠 Welcome to Admit Analytics Agent</strong></p>
                            <p>I'm your AI assistant! Ask me anything about trainers, sessions, locations, or domains. I'll understand and help you find exactly what you need! ✨</p>
                        </div>
                    </div>
                </div>
            </div>

            <div class="input-container">
                <form class="input-form" id="questionForm">
                    <input type="text" class="input-field" id="questionInput" 
                           placeholder="Ask me anything about trainers and sessions..." required>
                    <button type="submit" class="send-btn" id="sendBtn">Send</button>
                </form>
            </div>
        </div>

        <script>
            // Sidebar toggle functionality
            window.toggleSidebar = function() {
                const sidebar = document.getElementById('sidebar');
                const mainContent = document.getElementById('mainContent');
                const overlay = document.getElementById('sidebarOverlay');
                
                // Check if we're on mobile
                const isMobile = window.innerWidth <= 768;
                
                if (isMobile) {
                    // Mobile behavior - toggle mobile-open class and overlay
                    sidebar.classList.toggle('mobile-open');
                    overlay.classList.toggle('active');
                    
                    // Prevent body scroll when sidebar is open
                    if (sidebar.classList.contains('mobile-open')) {
                        document.body.style.overflow = 'hidden';
                    } else {
                        document.body.style.overflow = '';
                    }
                } else {
                    // Desktop behavior - toggle collapsed state
                    sidebar.classList.toggle('collapsed');
                    if (mainContent) {
                        mainContent.classList.toggle('sidebar-collapsed');
                    }
                    
                    // Save state to localStorage
                    const isCollapsed = sidebar.classList.contains('collapsed');
                    localStorage.setItem('sidebarCollapsed', isCollapsed);
                }
            };

            // Close mobile sidebar
            window.closeMobileSidebar = function() {
                const sidebar = document.getElementById('sidebar');
                const overlay = document.getElementById('sidebarOverlay');
                
                sidebar.classList.remove('mobile-open');
                overlay.classList.remove('active');
                document.body.style.overflow = '';
            };

            // Clear conversation
            window.clearConversation = function() {
                const messages = document.querySelectorAll('.message:not(.assistant):not(:first-child)');
                messages.forEach(msg => msg.remove());
                addMessage('Conversation history cleared. Ask me anything about your trainer data!');
            };

            // Add message to chat
            function addMessage(content, isUser = false) {
                const messagesContainer = document.getElementById('messages');
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${isUser ? 'user' : 'assistant'}`;

                const avatar = document.createElement('div');
                avatar.className = 'message-avatar';
                avatar.textContent = isUser ? 'U' : 'AI';

                const messageContent = document.createElement('div');
                messageContent.className = 'message-content';

                // Format content with proper line breaks and code blocks
                const formattedContent = content
                    .replace(/\\n/g, '<br>')
                    .replace(/```([\\s\\S]*?)```/g, '<pre>$1</pre>')
                    .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>');
                
                messageContent.innerHTML = formattedContent;

                messageDiv.appendChild(avatar);
                messageDiv.appendChild(messageContent);
                messagesContainer.appendChild(messageDiv);

                messagesContainer.scrollTop = messagesContainer.scrollHeight;
            }

            // Ask predefined question
            function askSuggestion(question) {
                document.getElementById('questionInput').value = question;
                send();
            }

            // Send question
            async function send() {
                const input = document.getElementById('questionInput');
                const sendBtn = document.getElementById('sendBtn');
                
                const question = input.value.trim();
                if (!question) return;

                addMessage(question, true);
                input.value = '';
                sendBtn.disabled = true;

                const loadingMsg = addLoadingMessage();

                try {
                    const response = await fetch('/ask', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ question: question })
                    });

                    const data = await response.json();
                    removeLoadingMessage(loadingMsg);

                    if (data && data.answer) {
                        addMessage(data.answer);
                    } else {
                        addMessage('❌ Sorry, I couldn\\'t process your request. Please try again.');
                    }

                } catch (error) {
                    removeLoadingMessage(loadingMsg);
                    addMessage(`❌ Connection error: ${error.message}`);
                } finally {
                    sendBtn.disabled = false;
                    input.focus();
                }
            }

            function addLoadingMessage() {
                const loadingContent = '<div class="loading">AI is analyzing your request...</div>';
                addMessage(loadingContent);
                return document.getElementById('messages').lastElementChild;
            }

            function removeLoadingMessage(loadingMsg) {
                if (loadingMsg && loadingMsg.parentNode) {
                    loadingMsg.parentNode.removeChild(loadingMsg);
                }
            }

            // Form submission
            document.getElementById('questionForm').addEventListener('submit', function(e) {
                e.preventDefault();
                send();
            });

            // Initialize on page load
            document.addEventListener('DOMContentLoaded', function() {
                // Initialize sidebar state from localStorage
                if (window.innerWidth > 768) {
                    const isCollapsed = localStorage.getItem('sidebarCollapsed') === 'true';
                    if (isCollapsed) {
                        document.getElementById('sidebar').classList.add('collapsed');
                        const mainContent = document.getElementById('mainContent');
                        if (mainContent) {
                            mainContent.classList.add('sidebar-collapsed');
                        }
                    }
                }
                
                // Focus input
                document.getElementById('questionInput').focus();
            });

            // Handle window resize
            window.addEventListener('resize', function() {
                const sidebar = document.getElementById('sidebar');
                const overlay = document.getElementById('sidebarOverlay');
                const mainContent = document.getElementById('mainContent');
                
                if (window.innerWidth > 768) {
                    // Desktop mode - clean up mobile classes
                    sidebar.classList.remove('mobile-open');
                    overlay.classList.remove('active');
                    document.body.style.overflow = '';
                    
                    // Restore desktop collapsed state
                    const isCollapsed = localStorage.getItem('sidebarCollapsed') === 'true';
                    if (isCollapsed) {
                        sidebar.classList.add('collapsed');
                        if (mainContent) {
                            mainContent.classList.add('sidebar-collapsed');
                        }
                    } else {
                        sidebar.classList.remove('collapsed');
                        if (mainContent) {
                            mainContent.classList.remove('sidebar-collapsed');
                        }
                    }
                } else {
                    // Mobile mode - clean up desktop classes
                    sidebar.classList.remove('collapsed');
                    if (mainContent) {
                        mainContent.classList.remove('sidebar-collapsed');
                    }
                }
            });
        </script>
    </body>
    </html>
    """)

@app.post("/ask")
async def ask_question(request: Dict[str, str]):
    question = request.get("question", "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="No question")
    try:
        answer = agent.answer_question(question)
        return {"question": question, "answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy", "type": "pure_ai"}

if __name__ == "__main__":
    print("🧠 Admin Analytic Agent")
    print("🌐 http://localhost:8010")
    uvicorn.run(app, host="0.0.0.0", port=8010, log_level="error")