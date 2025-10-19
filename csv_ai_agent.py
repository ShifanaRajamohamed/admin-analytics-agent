"""
Intelligent CSV-based AI Agent
Dynamically understands user questions and searches CSV data without hardcoded conditions.
"""

import pandas as pd
import re
from typing import List, Dict, Any
from difflib import SequenceMatcher
import numpy as np
import gspread
from google.oauth2.service_account import Credentials
import os
import logging

logger = logging.getLogger(__name__)

class GoogleSheetsIntelligentAgent:
    def __init__(self, 
                 google_sheet_id: str = None, 
                 trainer_worksheet_name: str = "trainer_details", 
                 session_worksheet_name: str = "trainer_session_details",
                 credentials_path: str = "credentials.json"):
        """Initialize the agent with Google Sheets data"""
        self.google_sheet_id = google_sheet_id
        self.trainer_worksheet_name = trainer_worksheet_name
        self.session_worksheet_name = session_worksheet_name
        self.credentials_path = credentials_path

        self.gc = self._authenticate_gspread()
        self.load_sheets_data()
    
    def _authenticate_gspread(self):
        """Authenticates with Google Sheets using service account credentials."""
        try:
            if not os.path.exists(self.credentials_path):
                logger.error(f"Credentials file not found at: {self.credentials_path}")
                raise FileNotFoundError(f"Credentials file not found at: {self.credentials_path}")

            scope = ['https://spreadsheets.google.com/feeds', 'https://www.googleapis.com/auth/drive']
            creds = Credentials.from_service_account_file(self.credentials_path, scopes=scope)
            gc = gspread.authorize(creds)
            logger.info("Successfully authenticated with Google Sheets.")
            return gc
        except Exception as e:
            logger.error(f"Error authenticating with Google Sheets: {e}")
            raise
            
    def load_sheets_data(self):
        """Load data from Google Sheets and create searchable content"""
        self.trainer_df = pd.DataFrame()
        self.session_df = pd.DataFrame()

        if not self.google_sheet_id:
            logger.warning("Google Sheet ID not provided. Cannot load data from Google Sheets.")
            return

        try:
            spreadsheet = self.gc.open_by_id(self.google_sheet_id)
            
            # Load trainer data
            try:
                trainer_worksheet = spreadsheet.worksheet(self.trainer_worksheet_name)
                self.trainer_df = pd.DataFrame(trainer_worksheet.get_all_records())
                logger.info(f"✅ Loaded {len(self.trainer_df)} trainers from worksheet '{self.trainer_worksheet_name}'")
            except gspread.exceptions.WorksheetNotFound:
                logger.warning(f"Trainer worksheet '{self.trainer_worksheet_name}' not found in Google Sheet ID: {self.google_sheet_id}")
            except Exception as e:
                logger.error(f"Error loading trainer data from Google Sheet: {e}")

            # Load session data
            try:
                session_worksheet = spreadsheet.worksheet(self.session_worksheet_name)
                self.session_df = pd.DataFrame(session_worksheet.get_all_records())
                logger.info(f"✅ Loaded {len(self.session_df)} sessions from worksheet '{self.session_worksheet_name}'")
            except gspread.exceptions.WorksheetNotFound:
                logger.warning(f"Session worksheet '{self.session_worksheet_name}' not found in Google Sheet ID: {self.google_sheet_id}")
            except Exception as e:
                logger.error(f"Error loading session data from Google Sheet: {e}")

        except gspread.exceptions.SpreadsheetNotFound:
            logger.error(f"Google Sheet with ID '{self.google_sheet_id}' not found.")
        except Exception as e:
            logger.error(f"Error accessing Google Sheet: {e}")
    
    def tokenize_and_extract_intent(self, question: str) -> Dict[str, Any]:
        """
        Tokenize question and extract intent, keywords, and search terms
        """
        question = question.lower().strip()
        
        # Remove common stop words but keep important ones
        stop_words = {'the', 'is', 'are', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        # Extract tokens
        tokens = re.findall(r'\b\w+\b', question)
        meaningful_tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
        
        # Determine intent based on question patterns
        intent = self._determine_intent(question, tokens)
        
        # Extract key entities (names, domains, topics)
        entities = self._extract_entities(meaningful_tokens)
        
        return {
            'original_question': question,
            'tokens': tokens,
            'meaningful_tokens': meaningful_tokens,
            'intent': intent,
            'entities': entities
        }
    
    def _determine_intent(self, question: str, tokens: List[str]) -> str:
        """Determine the user's intent from the question"""
        
        # Question type indicators
        if any(word in question for word in ['who', 'which', 'what trainer', 'what trainers']):
            if any(word in question for word in ['teach', 'taking', 'conduct', 'session', 'course']):
                return 'find_trainers_by_topic'
            else:
                return 'find_trainer_info'
        
        elif any(word in question for word in ['how many', 'count', 'number']):
            return 'count_query'
        
        elif any(word in question for word in ['show', 'list', 'display', 'all']):
            if 'trainer' in question and 'session' not in question:
                return 'list_trainers'
            elif 'session' in question:
                return 'list_sessions'
            else:
                return 'list_all'
        
        elif any(word in question for word in ['cost', 'price', 'charge', 'fee', 'expensive', 'cheap']):
            return 'cost_query'
        
        elif any(word in question for word in ['experience', 'experienced', 'senior', 'junior']):
            return 'experience_query'
        
        elif any(word in question for word in ['available', 'free', 'schedule']):
            return 'availability_query'
        
        else:
            return 'general_search'
    
    def _extract_entities(self, tokens: List[str]) -> Dict[str, List[str]]:
        """Extract entities like domains, names, etc. from tokens"""
        
        # Common domains/topics in training
        known_domains = [
            'blockchain', 'ai', 'ml', 'machine learning', 'artificial intelligence',
            'data science', 'python', 'java', 'devops', 'cloud', 'aws', 'azure',
            'docker', 'kubernetes', 'react', 'angular', 'nodejs', 'javascript',
            'testing', 'qa', 'automation', 'selenium', 'network', 'security',
            'cybersecurity', 'database', 'sql', 'mongodb', 'fullstack', 'frontend',
            'backend', 'mobile', 'android', 'ios', 'flutter', 'business intelligence'
        ]
        
        # Find matching domains
        found_domains = []
        for domain in known_domains:
            if any(domain_word in tokens for domain_word in domain.split()):
                found_domains.append(domain)
        
        # Extract potential names (capitalized words in original question)
        names = [token for token in tokens if token.istitle()]
        
        return {
            'domains': found_domains,
            'names': names,
            'all_keywords': tokens
        }
    
    def semantic_search(self, query_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform semantic search across both dataframes based on query intent
        """
        intent = query_info['intent']
        entities = query_info['entities']
        tokens = query_info['meaningful_tokens']
        
        results = {
            'trainers': [],
            'sessions': [],
            'summary': '',
            'intent': intent
        }
        
        # Search trainers dataframe
        if not self.trainer_df.empty:
            trainer_matches = self._search_dataframe(
                self.trainer_df, tokens, entities, 'trainer'
            )
            results['trainers'] = trainer_matches
        
        # Search sessions dataframe
        if not self.session_df.empty:
            session_matches = self._search_dataframe(
                self.session_df, tokens, entities, 'session'
            )
            results['sessions'] = session_matches
        
        return results
    
    def _search_dataframe(self, df: pd.DataFrame, tokens: List[str], entities: Dict[str, List[str]], df_type: str) -> List[Dict]:
        """Search a dataframe for relevant rows based on tokens and entities"""
        
        matches = []
        
        for idx, row in df.iterrows():
            score = 0
            row_dict = row.to_dict()
            
            # Convert all values to strings for searching
            row_text = ' '.join([str(val).lower() for val in row_dict.values() if pd.notna(val)])
            
            # Score based on token matches
            for token in tokens:
                if token in row_text:
                    score += 2
            
            # Higher score for domain matches
            for domain in entities['domains']:
                if domain in row_text:
                    score += 5
            
            # Score for name matches
            for name in entities['names']:
                if name.lower() in row_text:
                    score += 3
            
            # Add fuzzy matching for better results
            for token in tokens:
                for col_val in row_dict.values():
                    if pd.notna(col_val) and isinstance(col_val, str):
                        similarity = SequenceMatcher(None, token, col_val.lower()).ratio()
                        if similarity > 0.6:
                            score += similarity
            
            if score > 0:
                row_dict['_match_score'] = score
                matches.append(row_dict)
        
        # Sort by score and return top matches
        matches.sort(key=lambda x: x['_match_score'], reverse=True)
        return matches[:10]  # Return top 10 matches
    
    def format_response(self, results: Dict[str, Any], query_info: Dict[str, Any]) -> str:
        """Format the search results into a natural language response"""
        
        intent = results['intent']
        trainers = results['trainers']
        sessions = results['sessions']
        question = query_info['original_question']
        
        if not trainers and not sessions:
            return f"I couldn't find any relevant information for your question: '{question}'. Please try rephrasing or check if the data exists in the connected Google Sheet."
        
        response = f"Based on your question: '{question}'\n\n"
        
        # Format trainer results
        if trainers:
            response += f"🧑‍🏫 **RELEVANT TRAINERS** ({len(trainers)} found):\n"
            for i, trainer in enumerate(trainers[:5], 1):  # Show top 5
                response += f"{i}. "
                
                # Dynamically show relevant fields
                if 'Name' in trainer:
                    response += f"**{trainer['Name']}**"
                
                if 'Domain' in trainer:
                    response += f" | Domain: {trainer['Domain']}"
                
                if 'Experience (yrs)' in trainer:
                    response += f" | Experience: {trainer['Experience (yrs)']} years"
                
                if 'Per Day Charges (₹)' in trainer or 'Per Day Charges (â‚¹)' in trainer:
                    charge_key = 'Per Day Charges (₹)' if 'Per Day Charges (₹)' in trainer else 'Per Day Charges (â‚¹)'
                    response += f" | Daily Rate: ₹{trainer[charge_key]}"
                
                response += f" | Match Score: {trainer['_match_score']:.1f}\n"
            
            response += "\n"
        
        # Format session results
        if sessions:
            response += f"📅 **RELEVANT SESSIONS** ({len(sessions)} found):\n"
            for i, session in enumerate(sessions[:5], 1):  # Show top 5
                response += f"{i}. "
                
                if 'Trainer Name' in session:
                    response += f"**{session['Trainer Name']}**"
                
                if 'Topic' in session:
                    response += f" | Topic: {session['Topic']}"
                
                if 'Session Date' in session:
                    response += f" | Date: {session['Session Date']}"
                
                if 'Duration' in session:
                    response += f" | Duration: {session['Duration']}"
                
                if 'Mode' in session:
                    response += f" | Mode: {session['Mode']}"
                
                response += f" | Match Score: {session['_match_score']:.1f}\n"
        
        return response.strip()
    
    def answer_question(self, question: str) -> str:
        """
        Main method to answer any user question
        """
        logger.info(f"\n🔍 Processing question: '{question}'")
        
        # Step 1: Tokenize and understand intent
        query_info = self.tokenize_and_extract_intent(question)
        logger.info(f"📝 Intent: {query_info['intent']}")
        logger.info(f"🔑 Key entities: {query_info['entities']}")
        
        # Step 2: Search data
        results = self.semantic_search(query_info)
        
        # Step 3: Format response
        response = self.format_response(results, query_info)
        
        return response

def main():
    """Test the AI agent with various questions"""
    
    # Initialize the agent
    # NOTE: Replace with your actual Google Sheet ID and worksheet names for testing
    # Example: agent = GoogleSheetsIntelligentAgent(google_sheet_id="YOUR_SHEET_ID", trainer_worksheet_name="Trainers", session_worksheet_name="Sessions")
    print("Please provide the Google Sheet ID and worksheet names for testing.")
    
    # Test questions
    test_questions = [
        "Who can teach blockchain?",
        "Tell me about trainers who can take DevOps sessions",
        "Which trainer is most experienced in AI?",
        "Show me all trainers with their domains",
        "Who is the cheapest trainer for machine learning?",
        "What sessions are available for data science?",
        "How many trainers do we have?",
        "Who can conduct Python training?",
        "List all blockchain experts",
        "What is the cost for cloud training?",
        "Give me details about Akash Pillai",
        "Who teaches the most expensive courses?"
    ]
    
    print("🤖 Google Sheets Intelligent Agent - Testing Phase\n")
    print("=" * 60)
    
    # This part needs to be updated to instantiate the agent with actual sheet details
    # For now, it will just print a message.
    print("Agent not initialized for direct testing without Google Sheet ID.")
    print("Please provide Google Sheet ID and worksheet names to run tests.")

if __name__ == "__main__":
    main()
