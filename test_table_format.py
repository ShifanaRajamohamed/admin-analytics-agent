"""
Test the table formatting for the semantic agent
"""

from app import SemanticCSVAgent

def test_data_science_query():
    agent = SemanticCSVAgent()
    
    # Test data science query
    result = agent.answer_question("data science trainer details")
    
    print("=== RESULT ===")
    print(result)
    print("=== END ===")
    
    # Check if it contains HTML table
    if '<table' in result:
        print("✅ HTML table format detected")
    else:
        print("❌ No HTML table found")

if __name__ == "__main__":
    test_data_science_query()