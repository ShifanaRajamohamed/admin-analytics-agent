"""
Local Interactive Testing Script for CSV AI Agent
Run this offline to test the intelligent agent with your CSV data
"""

from csv_ai_agent import CSVIntelligentAgent
import os
import sys

def clear_screen():
    """Clear the console screen"""
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    """Print the application header"""
    print("=" * 70)
    print("🤖 CSV INTELLIGENT AI AGENT - LOCAL TESTING")
    print("=" * 70)
    print("Ask me anything about your trainer data!")
    print("Type 'quit', 'exit', or 'q' to stop")
    print("Type 'help' for example questions")
    print("Type 'clear' to clear screen")
    print("=" * 70)

def print_help():
    """Print example questions"""
    print("\n📝 EXAMPLE QUESTIONS YOU CAN ASK:")
    print("-" * 50)
    
    examples = [
        "Who can teach blockchain?",
        "Tell me about DevOps trainers",
        "Which trainer is most experienced in AI?",
        "Show me all trainers with their domains",
        "Who is the cheapest trainer for machine learning?",
        "What sessions are available for data science?",
        "How many trainers do we have?",
        "Who can conduct Python training?",
        "List all blockchain experts",
        "What is the cost for cloud training?",
        "Give me details about Akash Pillai",
        "Who teaches the most expensive courses?",
        "Which trainers are available online?",
        "Show me trainers with more than 10 years experience",
        "What topics does Arjun Kumar teach?",
        "Who can teach Docker and Kubernetes?",
        "Which trainer has the highest rating?",
        "Show me all Big Data trainers",
        "What is the average cost per day?",
        "Who teaches in Mumbai?"
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"{i:2d}. {example}")
    
    print("-" * 50)
    print("💡 TIP: You can ask in natural language - the AI will understand!")
    print()

def main():
    """Main interactive testing function"""
    
    # Initialize the agent
    print("🔄 Initializing CSV AI Agent...")
    try:
        agent = CSVIntelligentAgent()
        
        if agent.trainer_df.empty and agent.session_df.empty:
            print("❌ ERROR: No CSV data loaded!")
            print("Make sure 'trainer_details.csv' and 'trainer_session_details.csv' exist in the current directory.")
            return
        
        print(f"✅ Successfully loaded:")
        print(f"   📊 {len(agent.trainer_df)} trainers")
        print(f"   📅 {len(agent.session_df)} sessions")
        
    except Exception as e:
        print(f"❌ ERROR initializing agent: {e}")
        return
    
    # Start interactive session
    clear_screen()
    print_header()
    
    question_count = 0
    
    while True:
        try:
            # Get user input
            print(f"\n💬 Question #{question_count + 1}:")
            user_input = input("You: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thanks for testing the CSV AI Agent! Goodbye!")
                break
            
            elif user_input.lower() == 'help':
                print_help()
                continue
            
            elif user_input.lower() == 'clear':
                clear_screen()
                print_header()
                continue
            
            elif not user_input:
                print("❓ Please enter a question or type 'help' for examples.")
                continue
            
            # Process the question
            print("\n🤖 AI Agent is thinking...")
            print("-" * 50)
            
            try:
                answer = agent.answer_question(user_input)
                print(f"\n🎯 **ANSWER:**")
                print(answer)
                
            except Exception as e:
                print(f"❌ Error processing question: {e}")
            
            question_count += 1
            print("\n" + "=" * 70)
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted by user. Goodbye!")
            break
        
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            continue

def run_batch_test():
    """Run a batch of predefined test questions"""
    
    print("🧪 RUNNING BATCH TEST MODE")
    print("=" * 50)
    
    # Initialize agent
    agent = CSVIntelligentAgent()
    
    if agent.trainer_df.empty and agent.session_df.empty:
        print("❌ ERROR: No CSV data loaded!")
        return
    
    # Test questions
    test_questions = [
        "Who can teach blockchain?",
        "Tell me about DevOps trainers",
        "Which trainer is most experienced?",
        "Show me trainers with AI expertise",
        "What is the cost for cloud training?",
        "Who teaches in Mumbai?",
        "List all Big Data experts",
        "Which trainer has 15 years experience?",
        "Show me online sessions",
        "Who can conduct Docker training?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*60}")
        print(f"🔍 TEST {i}: {question}")
        print("="*60)
        
        try:
            answer = agent.answer_question(question)
            print(f"\n🎯 **ANSWER:**")
            print(answer)
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # Wait for user to continue
        input(f"\n⏸️  Press Enter to continue to test {i+1}/{len(test_questions)}...")
    
    print(f"\n✅ Batch test completed! Tested {len(test_questions)} questions.")

if __name__ == "__main__":
    print("🚀 CSV AI Agent Local Tester")
    print("\nChoose testing mode:")
    print("1. Interactive Mode (ask questions one by one)")
    print("2. Batch Test Mode (run predefined test questions)")
    
    while True:
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "1":
            main()
            break
        elif choice == "2":
            run_batch_test()
            break
        else:
            print("❌ Invalid choice. Please enter 1 or 2.")