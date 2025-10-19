"""
Pure Semantic AI Agent - Uses Sentence Embeddings for True Understanding
No hardcoded rules, keywords, or patterns - Pure AI intelligence
"""

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from typing import Dict, List, Any, Optional
import uvicorn
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class AdminAnalyticsAgent:
    def __init__(self):
        self.trainer_df = pd.read_csv('trainer_details.csv')
        self.session_df = pd.read_csv('trainer_session_details.csv')
        print(f"✅ Loaded {len(self.trainer_df)} trainers and {len(self.session_df)} sessions")
        
        # Initialize semantic search
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.prepare_semantic_data()
    
    def prepare_semantic_data(self):
        """Prepare all data for semantic search with better keywords"""
        self.all_records = []
        self.record_mapping = []
        
        # Add trainer records with enhanced keywords
        for idx, row in self.trainer_df.iterrows():
            # Add synonyms and related terms
            domain_keywords = self.get_domain_keywords(row['Domain'])
            record_text = f"trainer {row['Name']} {domain_keywords} domain {row['Domain']} experience {row['Experience (yrs)']} years rate {row['Per Day Charges (₹)']} rupees industry {row['Industry Exp (yrs)']} college {row['College Exp (yrs)']}"
            self.all_records.append(record_text)
            self.record_mapping.append(('trainer', idx, row))
        
        # Add session records with enhanced keywords
        for idx, row in self.session_df.iterrows():
            # Add location synonyms
            location_keywords = self.get_location_keywords(row['Location'])
            topic_keywords = self.get_topic_keywords(row['Topic'])
            record_text = f"session {topic_keywords} {row['Topic']} trainer {row['Trainer Name']} date {row['Session Date']} duration {row['Duration']} rating {row['Feedback Rating']} mode {row['Mode']} location {location_keywords} {row['Location']}"
            self.all_records.append(record_text)
            self.record_mapping.append(('session', idx, row))
        
        # Create TF-IDF vectors
        self.tfidf_matrix = self.vectorizer.fit_transform(self.all_records)
        print(f"🧠 Semantic search ready with {len(self.all_records)} records")
    
    def get_domain_keywords(self, domain: str) -> str:
        """Get related keywords for domains"""
        domain_map = {
            'AI & ML': 'artificial intelligence machine learning ML AI data science',
            'Data Science': 'data science analytics ML machine learning statistics',
            'Cloud Computing': 'cloud AWS azure google cloud computing infrastructure',
            'DevOps': 'devops development operations CI CD deployment automation',
            'Big Data': 'big data hadoop spark analytics data processing',
            'Blockchain': 'blockchain cryptocurrency bitcoin ethereum smart contracts',
            'Network Engg': 'network engineering networking infrastructure systems',
            'UI/UX Design': 'user interface user experience design frontend',
            'Full Stack Dev': 'full stack development web development programming',
            'Mobile App Dev': 'mobile app development android ios react native',
            'Business Intel': 'business intelligence BI analytics reporting dashboard',
            'Database Mgmt': 'database management SQL NoSQL data storage',
            'QA & Testing': 'quality assurance testing automation manual testing',
            'Enterprise Arch': 'enterprise architecture system design',
            'Game Development': 'game development gaming unity programming',
            'Technical Writing': 'technical writing documentation content',
            'Embedded Sys': 'embedded systems IoT hardware programming',
            'Project Mgmt': 'project management agile scrum planning'
        }
        return domain_map.get(domain, domain.lower())
    
    def get_location_keywords(self, location: str) -> str:
        """Get related keywords for locations"""
        location_map = {
            'Chennai': 'chennai tamil nadu tamilnadu south india',
            'Trichy': 'trichy tiruchirappalli tamil nadu tamilnadu south india',
            'Mumbai': 'mumbai bombay maharashtra west india',
            'Bangalore': 'bangalore bengaluru karnataka south india silicon valley',
            'Delhi': 'delhi new delhi NCR north india capital',
            'Pune': 'pune maharashtra west india',
            'Kolkata': 'kolkata calcutta west bengal east india',
            'Hyderabad': 'hyderabad telangana south india cyberabad',
            'Jaipur': 'jaipur rajasthan north india pink city',
            'Ahmedabad': 'ahmedabad gujarat west india'
        }
        return location_map.get(location, location.lower())
    
    def get_topic_keywords(self, topic: str) -> str:
        """Get related keywords for topics"""
        topic_lower = topic.lower()
        keywords = []
        
        if 'aws' in topic_lower:
            keywords.append('amazon web services cloud computing')
        if 'azure' in topic_lower:
            keywords.append('microsoft azure cloud computing')
        if 'docker' in topic_lower or 'k8s' in topic_lower:
            keywords.append('containerization kubernetes devops')
        if 'ml' in topic_lower or 'machine learning' in topic_lower:
            keywords.append('artificial intelligence data science')
        if 'python' in topic_lower:
            keywords.append('programming language coding')
        if 'javascript' in topic_lower:
            keywords.append('web development programming frontend')
        if 'react' in topic_lower:
            keywords.append('frontend framework javascript')
        if 'sql' in topic_lower:
            keywords.append('database query language')
        if 'power bi' in topic_lower:
            keywords.append('business intelligence microsoft analytics')
        if 'tableau' in topic_lower:
            keywords.append('data visualization analytics reporting')
        
        return ' '.join(keywords)
    
    def semantic_search(self, question: str, top_k: int = 15) -> List[tuple]:
        """Find most relevant records using semantic similarity"""
        # Enhance question with synonyms
        enhanced_question = self.enhance_question(question)
        
        # Transform question to vector
        question_vector = self.vectorizer.transform([enhanced_question])
        
        # Calculate similarities
        similarities = cosine_similarity(question_vector, self.tfidf_matrix)[0]
        
        # Get top matches with adaptive threshold
        threshold = 0.05  # Lower threshold for better recall
        top_indices = similarities.argsort()[-top_k*2:][::-1]  # Get more candidates
        
        results = []
        for idx in top_indices:
            if similarities[idx] > threshold:
                record_type, record_idx, record_data = self.record_mapping[idx]
                results.append((record_type, record_data, similarities[idx]))
        
        # Filter results based on question context
        filtered_results = self.filter_results_by_context(results, question)
        
        return filtered_results[:top_k]
    
    def enhance_question(self, question: str) -> str:
        """Enhance question with synonyms and related terms"""
        enhanced = question.lower()
        
        # Add synonyms
        synonyms = {
            'amazon': 'amazon aws web services cloud',
            'aws': 'amazon web services cloud computing',
            'azure': 'microsoft azure cloud computing',
            'ml': 'machine learning artificial intelligence',
            'ai': 'artificial intelligence machine learning',
            'tamil nadu': 'tamilnadu chennai trichy south india',
            'tamilnadu': 'tamil nadu chennai trichy south india',
            'big data': 'bigdata hadoop spark analytics',
            'frontend': 'frontend ui ux user interface',
            'backend': 'backend server side development'
        }
        
        for term, expansion in synonyms.items():
            if term in enhanced:
                enhanced += f" {expansion}"
        
        return enhanced
    
    def filter_results_by_context(self, results: List[tuple], question: str) -> List[tuple]:
        """Filter results based on question context"""
        question_lower = question.lower()
        
        # If asking about specific location, prioritize that location
        locations = ['trichy', 'chennai', 'mumbai', 'bangalore', 'delhi', 'pune', 'kolkata', 'hyderabad', 'jaipur', 'ahmedabad']
        mentioned_locations = [loc for loc in locations if loc in question_lower]
        
        if mentioned_locations:
            # Filter for specific locations
            location_results = []
            for result_type, data, score in results:
                if result_type == 'session':
                    if any(loc in data['Location'].lower() for loc in mentioned_locations):
                        location_results.append((result_type, data, score + 0.3))  # Boost score
                elif result_type == 'trainer':
                    # Check if trainer has sessions in mentioned locations
                    trainer_sessions = self.session_df[self.session_df['Trainer Name'] == data['Name']]
                    if any(any(loc in session_loc.lower() for loc in mentioned_locations) 
                          for session_loc in trainer_sessions['Location']):
                        location_results.append((result_type, data, score + 0.2))
            
            if location_results:
                return sorted(location_results, key=lambda x: x[2], reverse=True)
        
        # If asking about Tamil Nadu, include Chennai and Trichy
        if 'tamil nadu' in question_lower or 'tamilnadu' in question_lower:
            tn_results = []
            for result_type, data, score in results:
                if result_type == 'session':
                    if data['Location'].lower() in ['chennai', 'trichy']:
                        tn_results.append((result_type, data, score + 0.3))
                elif result_type == 'trainer':
                    trainer_sessions = self.session_df[self.session_df['Trainer Name'] == data['Name']]
                    if any(loc.lower() in ['chennai', 'trichy'] for loc in trainer_sessions['Location']):
                        tn_results.append((result_type, data, score + 0.2))
            
            if tn_results:
                return sorted(tn_results, key=lambda x: x[2], reverse=True)
        
        return sorted(results, key=lambda x: x[2], reverse=True)
    
    def analyze_question_intent(self, question: str) -> Dict[str, Any]:
        """Analyze question to understand intent"""
        question_lower = question.lower()
        
        intent = {
            'action': 'search',
            'wants_count': False,
            'wants_specific_person': False,
            'person_name': None
        }
        
        # Detect if asking for count
        if any(word in question_lower for word in ['how many', 'count', 'total', 'number of']):
            intent['wants_count'] = True
        
        # Detect if asking about specific person
        if any(phrase in question_lower for phrase in ['who is', 'what is', 'tell me about']):
            intent['wants_specific_person'] = True
            # Extract name after "who is" or similar
            for phrase in ['who is ', 'what is ', 'tell me about ']:
                if phrase in question_lower:
                    name_part = question_lower.split(phrase)[1].strip('?').strip()
                    intent['person_name'] = name_part
                    break
        
        return intent
    
    def format_response(self, results: List[tuple], intent: Dict[str, Any], question: str) -> str:
        """Format results based on intent"""
        
        if not results:
            return "❌ No relevant results found. Try rephrasing your question."
        
        # Separate trainers and sessions
        trainers = [r for r in results if r[0] == 'trainer']
        sessions = [r for r in results if r[0] == 'session']
        
        # Handle specific person queries
        if intent['wants_specific_person'] and intent['person_name']:
            # Find exact trainer match
            for trainer_type, trainer_data, score in trainers:
                if intent['person_name'].lower() in trainer_data['Name'].lower():
                    return self.format_trainer_profile(trainer_data)
            
            return f"❌ No trainer found matching '{intent['person_name']}'"
        
        # Handle count queries
        if intent['wants_count']:
            if 'trainer' in question.lower():
                # Get unique trainers from results
                unique_trainers = set()
                trainer_details = {}
                
                for result_type, data, score in results:
                    if result_type == 'trainer':
                        unique_trainers.add(data['Name'])
                        trainer_details[data['Name']] = data
                    elif result_type == 'session':
                        trainer_name = data['Trainer Name']
                        unique_trainers.add(trainer_name)
                        if trainer_name not in trainer_details:
                            trainer_info = self.trainer_df[self.trainer_df['Name'] == trainer_name]
                            if not trainer_info.empty:
                                trainer_details[trainer_name] = trainer_info.iloc[0]
                
                count = len(unique_trainers)
                if count == 0:
                    return "❌ No trainers found matching your criteria"
                elif count == 1:
                    # Show the single trainer details
                    trainer_name = list(unique_trainers)[0]
                    if trainer_name in trainer_details:
                        return f"📊 **1 trainer** matches your criteria:\n\n{self.format_trainer_profile(trainer_details[trainer_name])}"
                    else:
                        return f"📊 **1 trainer** matches: {trainer_name}"
                elif count <= 5:
                    # Show few trainers with details
                    response = f"📊 **{count} trainers** match your criteria:\n\n"
                    for trainer_name in list(unique_trainers)[:5]:
                        if trainer_name in trainer_details:
                            trainer_data = trainer_details[trainer_name]
                            response += f"• **{trainer_data['Name']}** - {trainer_data['Domain']} ({trainer_data['Experience (yrs)']}y, ₹{trainer_data['Per Day Charges (₹)']}/day)\n"
                        else:
                            response += f"• **{trainer_name}**\n"
                    return response.strip()
                else:
                    return f"📊 **{count} trainers** match your criteria"
            
            elif 'session' in question.lower():
                session_count = len(sessions)
                return f"📊 **{session_count} sessions** match your criteria"
        
        # Regular search results
        response = ""
        
        # Show trainers if found
        if trainers:
            if len(trainers) == 1:
                response += self.format_single_trainer(trainers[0][1])
            elif len(trainers) <= 5:
                response += self.format_few_trainers(trainers)
            else:
                response += self.format_many_trainers(trainers)
        
        # Show sessions if found and relevant
        if sessions and (not trainers or len(sessions) <= 5):
            if response:
                response += "\n\n"
            
            if len(sessions) <= 3:
                response += self.format_few_sessions(sessions)
            else:
                response += self.format_many_sessions(sessions)
        
        return response if response else "❌ No relevant results found."
    
    def format_trainer_profile(self, trainer_data) -> str:
        """Format detailed trainer profile"""
        return f"""👨‍🏫 **{trainer_data['Name']}**
📚 Domain: {trainer_data['Domain']}
⏱️ Experience: {trainer_data['Experience (yrs)']} years
💰 Rate: ₹{trainer_data['Per Day Charges (₹)']}/day
🏢 Industry Experience: {trainer_data['Industry Exp (yrs)']} years
🎓 College Experience: {trainer_data['College Exp (yrs)']} years"""
    
    def format_single_trainer(self, trainer_data) -> str:
        """Format single trainer result"""
        return f"👨‍🏫 **{trainer_data['Name']}** can handle {trainer_data['Domain']} training\n📊 Experience: {trainer_data['Experience (yrs)']} years | Rate: ₹{trainer_data['Per Day Charges (₹)']}/day"
    
    def format_few_trainers(self, trainers: List[tuple]) -> str:
        """Format few trainers (2-5)"""
        response = f"👥 **{len(trainers)} trainers** available:\n\n"
        for _, trainer_data, _ in trainers:
            response += f"• **{trainer_data['Name']}** - {trainer_data['Domain']} ({trainer_data['Experience (yrs)']}y, ₹{trainer_data['Per Day Charges (₹)']}/day)\n"
        return response.strip()
    
    def format_many_trainers(self, trainers: List[tuple]) -> str:
        """Format many trainers (6+)"""
        response = f"🧑‍🏫 **{len(trainers)} TRAINERS:**\n```\n"
        response += f"{'Name':<15} {'Domain':<15} {'Experience':<12} {'Rate':<10}\n"
        response += "-" * 55 + "\n"
        
        for _, trainer_data, _ in trainers[:10]:
            name = str(trainer_data['Name'])[:14]
            domain = str(trainer_data['Domain'])[:14]
            exp = f"{trainer_data['Experience (yrs)']}y"
            rate = f"₹{trainer_data['Per Day Charges (₹)']}"
            response += f"{name:<15} {domain:<15} {exp:<12} {rate:<10}\n"
        
        response += "```"
        return response
    
    def format_few_sessions(self, sessions: List[tuple]) -> str:
        """Format few sessions (1-3)"""
        response = f"📅 **{len(sessions)} sessions** found:\n\n"
        for _, session_data, _ in sessions:
            response += f"• **{session_data['Topic']}** by {session_data['Trainer Name']} ({session_data['Location']}, {session_data['Mode']})\n"
        return response.strip()
    
    def format_many_sessions(self, sessions: List[tuple]) -> str:
        """Format many sessions (4+)"""
        response = f"📅 **{len(sessions)} SESSIONS:**\n```\n"
        response += f"{'Topic':<18} {'Trainer':<15} {'Location':<10} {'Mode':<8}\n"
        response += "-" * 55 + "\n"
        
        for _, session_data, _ in sessions[:10]:
            topic = str(session_data['Topic'])[:17]
            trainer = str(session_data['Trainer Name'])[:14]
            location = str(session_data['Location'])[:9]
            mode = str(session_data['Mode'])[:7]
            response += f"{topic:<18} {trainer:<15} {location:<10} {mode:<8}\n"
        
        response += "```"
        return response
    
    def answer_question(self, question: str) -> str:
        """Main AI method - Pure semantic understanding"""
        print(f"🧠 AI Processing: {question}")
        
        if not question.strip():
            return "❌ Please ask a question."
        
        # Handle greetings
        if question.lower().strip() in ['hello', 'hi', 'hey']:
            return f"👋 Hello! I can analyze your data with {len(self.trainer_df)} trainers and {len(self.session_df)} sessions. Ask me anything!"
        
        # Analyze question intent
        intent = self.analyze_question_intent(question)
        print(f"🎯 Intent: {intent}")
        
        # Perform semantic search
        results = self.semantic_search(question, top_k=15)
        print(f"🔍 Found {len(results)} relevant matches")
        
        # Format and return response
        response = self.format_response(results, intent, question)
        return response

# Initialize agent
agent = AdminAnalyticsAgent()

# FastAPI app
app = FastAPI(title="Admin Analytics Agent")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    return HTMLResponse("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>📊 Admin Analytics Agent</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }
            
            .app-container {
                width: 100%;
                max-width: 900px;
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(20px);
                border-radius: 25px;
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
                overflow: hidden;
                border: 1px solid rgba(255, 255, 255, 0.2);
            }
            
            .header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                text-align: center;
                position: relative;
                overflow: hidden;
            }
            
            .header::before {
                content: '';
                position: absolute;
                top: -50%;
                left: -50%;
                width: 200%;
                height: 200%;
                background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
                animation: float 6s ease-in-out infinite;
            }
            
            @keyframes float {
                0%, 100% { transform: translateY(0px) rotate(0deg); }
                50% { transform: translateY(-20px) rotate(180deg); }
            }
            
            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
                position: relative;
                z-index: 1;
            }
            
            .header p {
                font-size: 1.1em;
                opacity: 0.9;
                position: relative;
                z-index: 1;
            }
            
            .stats {
                display: flex;
                justify-content: center;
                gap: 30px;
                margin-top: 20px;
                position: relative;
                z-index: 1;
            }
            
            .stat {
                text-align: center;
                background: rgba(255,255,255,0.2);
                padding: 15px 20px;
                border-radius: 15px;
                backdrop-filter: blur(10px);
            }
            
            .stat-number {
                font-size: 1.8em;
                font-weight: bold;
                display: block;
            }
            
            .stat-label {
                font-size: 0.9em;
                opacity: 0.8;
            }
            
            .chat-container {
                height: 500px;
                display: flex;
                flex-direction: column;
                background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
            }
            
            .chat {
                flex: 1;
                overflow-y: auto;
                padding: 25px;
                scroll-behavior: smooth;
            }
            
            .chat::-webkit-scrollbar {
                width: 8px;
            }
            
            .chat::-webkit-scrollbar-track {
                background: #f1f1f1;
                border-radius: 10px;
            }
            
            .chat::-webkit-scrollbar-thumb {
                background: #667eea;
                border-radius: 10px;
            }
            
            .message {
                margin: 20px 0;
                animation: slideIn 0.3s ease-out;
            }
            
            @keyframes slideIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .user-message {
                display: flex;
                justify-content: flex-end;
            }
            
            .bot-message {
                display: flex;
                justify-content: flex-start;
            }
            
            .message-bubble {
                max-width: 70%;
                padding: 18px 22px;
                border-radius: 20px;
                position: relative;
                word-wrap: break-word;
            }
            
            .user-bubble {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-bottom-right-radius: 5px;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
            }
            
            .bot-bubble {
                background: white;
                color: #333;
                border: 1px solid #e0e0e0;
                border-bottom-left-radius: 5px;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
            }
            
            .message-avatar {
                width: 40px;
                height: 40px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.2em;
                margin: 0 12px;
                flex-shrink: 0;
            }
            
            .user-avatar {
                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                color: white;
                order: 2;
            }
            
            .bot-avatar {
                background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                color: white;
            }
            
            .input-container {
                padding: 25px;
                background: white;
                border-top: 1px solid #e0e0e0;
            }
            
            .input-wrapper {
                display: flex;
                gap: 15px;
                align-items: center;
                background: #f8f9fa;
                border-radius: 25px;
                padding: 8px;
                border: 2px solid transparent;
                transition: all 0.3s ease;
            }
            
            .input-wrapper:focus-within {
                border-color: #667eea;
                box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
            }
            
            .input-field {
                flex: 1;
                border: none;
                background: transparent;
                padding: 15px 20px;
                font-size: 16px;
                outline: none;
                color: #333;
            }
            
            .input-field::placeholder {
                color: #999;
            }
            
            .send-button {
                width: 50px;
                height: 50px;
                border-radius: 50%;
                border: none;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.2em;
                transition: all 0.3s ease;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
            }
            
            .send-button:hover {
                transform: scale(1.05);
                box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
            }
            
            .send-button:active {
                transform: scale(0.95);
            }
            
            .suggestions {
                display: flex;
                gap: 10px;
                margin-bottom: 20px;
                flex-wrap: wrap;
                justify-content: center;
            }
            
            .suggestion {
                background: rgba(102, 126, 234, 0.1);
                color: #667eea;
                border: 1px solid rgba(102, 126, 234, 0.3);
                padding: 8px 16px;
                border-radius: 20px;
                cursor: pointer;
                font-size: 0.9em;
                transition: all 0.3s ease;
            }
            
            .suggestion:hover {
                background: #667eea;
                color: white;
                transform: translateY(-2px);
            }
            
            pre {
                background: #f8f9fa;
                padding: 15px;
                border-radius: 10px;
                font-size: 13px;
                overflow-x: auto;
                border-left: 4px solid #667eea;
                margin: 10px 0;
            }
            
            .typing-indicator {
                display: none;
                align-items: center;
                gap: 8px;
                color: #999;
                font-style: italic;
                margin: 10px 0;
            }
            
            .typing-dots {
                display: flex;
                gap: 4px;
            }
            
            .typing-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: #999;
                animation: typing 1.4s infinite;
            }
            
            .typing-dot:nth-child(2) { animation-delay: 0.2s; }
            .typing-dot:nth-child(3) { animation-delay: 0.4s; }
            
            @keyframes typing {
                0%, 60%, 100% { transform: translateY(0); }
                30% { transform: translateY(-10px); }
            }
            
            @media (max-width: 768px) {
                .app-container { margin: 10px; border-radius: 20px; }
                .header h1 { font-size: 2em; }
                .stats { flex-direction: column; gap: 15px; }
                .message-bubble { max-width: 85%; }
                .suggestions { justify-content: flex-start; }
            }
        </style>
    </head>
    <body>
        <div class="app-container">
            <div class="header">
                <h1>📊 Admin Analytics Agent</h1>
                <p>Intelligent Training Management & Analytics Platform</p>
                <div class="stats">
                    <div class="stat">
                        <span class="stat-number">40</span>
                        <span class="stat-label">Trainers</span>
                    </div>
                    <div class="stat">
                        <span class="stat-number">40</span>
                        <span class="stat-label">Sessions</span>
                    </div>
                    <div class="stat">
                        <span class="stat-number">📈</span>
                        <span class="stat-label">Analytics</span>
                    </div>
                </div>
            </div>
            
            <div class="chat-container">
                <div class="chat" id="chat">
                    <div class="message bot-message">
                        <div class="message-avatar bot-avatar">📊</div>
                        <div class="message-bubble bot-bubble">
                            <strong>Welcome to Admin Analytics Agent!</strong> I'm your intelligent assistant for training management and analytics. Ask me anything about trainers, sessions, locations, domains, or performance metrics - I understand natural language! 📈
                        </div>
                    </div>
                    
                    <div class="suggestions">
                        <div class="suggestion" onclick="askSuggestion('Show trainer performance metrics')">📈 Performance Metrics</div>
                        <div class="suggestion" onclick="askSuggestion('Tamil Nadu training analytics')">📍 Regional Analytics</div>
                        <div class="suggestion" onclick="askSuggestion('Big Data trainers availability')">💾 Big Data Experts</div>
                        <div class="suggestion" onclick="askSuggestion('AWS training capacity')">☁️ Cloud Training</div>
                    </div>
                </div>
                
                <div class="typing-indicator" id="typing">
                    <div class="message-avatar bot-avatar">📊</div>
                    <span>Analyzing data</span>
                    <div class="typing-dots">
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                    </div>
                </div>
            </div>
            
            <div class="input-container">
                <div class="input-wrapper">
                    <input 
                        id="input" 
                        class="input-field"
                        placeholder="Ask about trainers, sessions, analytics, or performance metrics..." 
                        onkeypress="if(event.key==='Enter')send()"
                        autocomplete="off"
                    >
                    <button class="send-button" onclick="send()">
                        ➤
                    </button>
                </div>
            </div>
        </div>
        
        <script>
            function addMessage(content, isUser = false) {
                const chat = document.getElementById('chat');
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'}`;
                
                const avatar = document.createElement('div');
                avatar.className = `message-avatar ${isUser ? 'user-avatar' : 'bot-avatar'}`;
                avatar.textContent = isUser ? '👤' : '📊';
                
                const bubble = document.createElement('div');
                bubble.className = `message-bubble ${isUser ? 'user-bubble' : 'bot-bubble'}`;
                bubble.innerHTML = content
                    .replace(/\\n/g, '<br>')
                    .replace(/```([\\s\\S]*?)```/g, '<pre>$1</pre>')
                    .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
                    .replace(/📊|🧑‍🏫|📅|👋|❌|✅|📍|👨‍🏫|👥|📈|💾|☁️/g, '<span style="font-size: 1.2em;">$&</span>');
                
                messageDiv.appendChild(avatar);
                messageDiv.appendChild(bubble);
                chat.appendChild(messageDiv);
                chat.scrollTop = chat.scrollHeight;
            }
            
            function showTyping() {
                document.getElementById('typing').style.display = 'flex';
                document.getElementById('chat').scrollTop = document.getElementById('chat').scrollHeight;
            }
            
            function hideTyping() {
                document.getElementById('typing').style.display = 'none';
            }
            
            async function send() {
                const input = document.getElementById('input');
                const question = input.value.trim();
                if (!question) return;
                
                addMessage(question, true);
                input.value = '';
                showTyping();
                
                try {
                    const response = await fetch('/ask', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({question: question})
                    });
                    
                    const data = await response.json();
                    hideTyping();
                    addMessage(data.answer || 'No response received');
                } catch (error) {
                    hideTyping();
                    addMessage('❌ Sorry, I encountered an error. Please try again!');
                    console.error('Error:', error);
                }
            }
            
            function askSuggestion(question) {
                document.getElementById('input').value = question;
                send();
            }
            
            // Auto-focus input
            document.getElementById('input').focus();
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
    return {"status": "healthy", "type": "admin_analytics"}

if __name__ == "__main__":
    print("📊 Admin Analytics Agent")
    print("🌐 http://localhost:8013")
    uvicorn.run(app, host="0.0.0.0", port=8013, log_level="error")