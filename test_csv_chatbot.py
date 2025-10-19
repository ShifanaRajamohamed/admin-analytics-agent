import pandas as pd
import os

# Load CSV data
def load_csv_data():
    trainer_data = []
    session_data = []
    
    try:
        if os.path.exists("trainer_details.csv"):
            trainer_df = pd.read_csv("trainer_details.csv")
            trainer_data = trainer_df.to_dict('records')
            print(f"✅ Loaded {len(trainer_data)} trainers from trainer_details.csv")
        
        if os.path.exists("trainer_session_details.csv"):
            session_df = pd.read_csv("trainer_session_details.csv")
            session_data = session_df.to_dict('records')
            print(f"✅ Loaded {len(session_data)} sessions from trainer_session_details.csv")
            
    except Exception as e:
        print(f"Error loading CSV files: {e}")
    
    return trainer_data, session_data

def chatbot_response(user_input: str, trainer_data, session_data) -> str:
    """Process user input and return response based on CSV data"""
    user_input = user_input.lower().strip()
    print(f"DEBUG: Processing query: '{user_input}'")
    
    if any(phrase in user_input for phrase in [
        "blockchain", "who is taking session on", "who are taking session on", 
        "trainers for", "sessions on", "taking session on", "trainers on",
        "who teaches", "who can teach", "instructors for", "experts in",
        "tell me the trainers who can take"
    ]):
        # Extract topic
        topic = "blockchain"  # Default for blockchain queries
        
        if "blockchain" in user_input:
            topic = "blockchain"
        elif "block chain" in user_input:
            topic = "blockchain"
        
        print(f"DEBUG: Searching for topic: '{topic}'")
        
        # Search in sessions
        matching_sessions = []
        for row in session_data:
            session_topic = str(row.get('Topic', '')).lower()
            if topic.lower() in session_topic:
                matching_sessions.append(row)
        
        # Search in trainer domains
        matching_trainers = []
        for row in trainer_data:
            trainer_domain = str(row.get('Domain', '')).lower()
            if topic.lower() in trainer_domain:
                matching_trainers.append(row)
        
        print(f"DEBUG: Found {len(matching_sessions)} sessions and {len(matching_trainers)} trainers for '{topic}'")
        
        if matching_sessions or matching_trainers:
            response = f"Results for '{topic}' from your CSV files:\n\n"
            
            if matching_sessions:
                response += f"📅 ACTIVE SESSIONS ({len(matching_sessions)} found):\n"
                for i, session in enumerate(matching_sessions, 1):
                    trainer_name = session.get('Trainer Name', 'Unknown')
                    session_topic = session.get('Topic', 'Unknown')
                    session_date = session.get('Session Date', 'N/A')
                    duration = session.get('Duration', 'N/A')
                    
                    response += f"{i}. Trainer: {trainer_name}\n"
                    response += f"   Topic: {session_topic}\n"
                    response += f"   Date: {session_date}\n"
                    response += f"   Duration: {duration}\n\n"
            
            if matching_trainers:
                response += f"👨‍🏫 AVAILABLE TRAINERS ({len(matching_trainers)} found):\n"
                for i, trainer in enumerate(matching_trainers, 1):
                    name = trainer.get('Name', 'Unknown')
                    domain = trainer.get('Domain', 'Unknown')
                    experience = trainer.get('Experience (yrs)', 'N/A')
                    per_day_charge = trainer.get('Per Day Charges (₹)', 'N/A')
                    
                    response += f"{i}. Trainer: {name}\n"
                    response += f"   Domain: {domain}\n"
                    response += f"   Experience: {experience} years\n"
                    response += f"   Per Day Charge: ₹{per_day_charge}\n\n"
            
            return response.strip()
        else:
            return f"No trainers or sessions found for '{topic}' in your CSV files."
    
    return "Please ask about blockchain or other topics."

# Test the chatbot
if __name__ == "__main__":
    trainer_data, session_data = load_csv_data()
    
    test_queries = [
        "who is taking session on blockchain",
        "blockchain trainers",
        "tell me the trainers who can take blockchain"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Query: {query}")
        response = chatbot_response(query, trainer_data, session_data)
        print("📝 Response:")
        print(response)
        print("-" * 50)