import os
import json
import time
import re
import string
from collections import Counter
from prodigy_doiechi import ProdigyDoiechi
from prodigy_sara import SaraChatBot
from function_executor import FunctionExecutor

class QueryUnderstanding:
    """Enhanced query understanding and intent analysis"""
    
    def __init__(self):
        self.complex_indicators = [
            'explain', 'describe', 'analyze', 'discuss', 'compare', 'contrast',
            'what is', 'how does', 'why is', 'tell me about', 'elaborate on',
            'break down', 'detailed explanation', 'comprehensive', 'in depth',
            'define', 'concept', 'theory', 'principle', 'mechanism', 'process'
        ]
        
        self.simple_indicators = [
            'time', 'date', 'calculator', 'joke', 'quote', 'weather',
            'hello', 'hi', 'hey', 'bye', 'thank', 'thanks'
        ]
        
        # Common ambiguous words that need context
        self.ambiguous_words = {
            'principal': ['school', 'education', 'head', 'chief', 'main', 'primary', 'physics', 'money'],
            'principle': ['basic', 'fundamental', 'concept', 'theory', 'law', 'moral', 'ethics'],
            'bank': ['money', 'finance', 'river', 'side', 'slope'],
            'date': ['calendar', 'romantic', 'fruit', 'appointment'],
            'spring': ['season', 'coil', 'water', 'jump']
        }

    def analyze_complexity(self, user_input):
        """Analyze if the query is complex and requires Sara model"""
        user_input_lower = user_input.lower()
        
        # Check for complex question indicators
        complex_score = 0
        for indicator in self.complex_indicators:
            if indicator in user_input_lower:
                complex_score += 2
        
        # Check query length
        word_count = len(user_input.split())
        if word_count > 6:
            complex_score += 1
        if word_count > 10:
            complex_score += 1
        
        # Check for question words that indicate complexity
        question_words = ['what', 'how', 'why', 'explain', 'describe']
        if any(user_input_lower.startswith(word) for word in question_words):
            complex_score += 1
        
        return complex_score >= 2  # Require at least 2 complexity points

    def resolve_ambiguity(self, user_input):
        """Resolve ambiguous words using context"""
        user_input_lower = user_input.lower()
        words = user_input_lower.translate(str.maketrans('', '', string.punctuation)).split()
        word_freq = Counter(words)
        
        resolved_context = []
        
        for ambiguous_word, contexts in self.ambiguous_words.items():
            if ambiguous_word in user_input_lower:
                # Check which context words appear in the query
                matching_contexts = []
                for context in contexts:
                    if context in user_input_lower:
                        matching_contexts.append(context)
                
                if matching_contexts:
                    resolved_context.append(f"'{ambiguous_word}' likely means: {', '.join(matching_contexts)}")
        
        return resolved_context

    def should_use_sara_directly(self, user_input):
        """Determine if we should skip to Sara model directly"""
        user_input_lower = user_input.lower()
        
        # Direct Sara triggers - complex questions that need detailed answers
        sara_triggers = [
            'explain', 'describe in detail', 'what is the concept',
            'how does it work', 'tell me about', 'analyze',
            'compare and contrast', 'what are the principles',
            'explain the concept', 'detailed explanation'
        ]
        
        for trigger in sara_triggers:
            if trigger in user_input_lower:
                return True
        
        # Check for complex academic/scientific topics
        academic_terms = [
            'quantum', 'physics', 'chemistry', 'biology', 'mathematics',
            'philosophy', 'psychology', 'engineering', 'computer science',
            'theory of', 'principle of', 'law of', 'concept of'
        ]
        
        for term in academic_terms:
            if term in user_input_lower:
                return True
        
        return self.analyze_complexity(user_input)

class IntegratedChatSystem:
    def __init__(self, intents_path="intents.json", model_dir="models", memory_dir="memory"):
        print("🚀 Initializing Integrated Chat System...")
        
        # Set up paths
        self.model_dir = model_dir
        self.memory_dir = memory_dir
        self.memory_file = os.path.join(memory_dir, "memory.json")
        self.intents_path = intents_path
        
        # Create directories if they don't exist
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(memory_dir, exist_ok=True)
        
        # Initialize query understanding
        self.query_analyzer = QueryUnderstanding()
        
        # Initialize memory
        self._init_memory()
        
        # Initialize function executor with memory
        self.function_executor = FunctionExecutor(self.memory_file)
        
        # Initialize small Prodigy model with function executor
        prodigy_model_path = os.path.join(model_dir, "prodigy_model.pth")
        prodigy_dims_path = os.path.join(model_dir, "prodigy_dimensions.json")
        
        self.prodigy = ProdigyDoiechi(
            intents_path, 
            function_executor=self.function_executor,
            model_path=prodigy_model_path,
            dims_path=prodigy_dims_path
        )
        
        # Check if Prodigy model exists, otherwise train it
        if os.path.exists(prodigy_model_path) and os.path.exists(prodigy_dims_path):
            print("📦 Loading pre-trained Prodigy model...")
            self.prodigy.parse_intents()
            self.prodigy.prepare_data()
            self.prodigy.load_model(prodigy_model_path, prodigy_dims_path)
        else:
            print("🔄 Training Prodigy model...")
            self.prodigy.parse_intents()
            self.prodigy.prepare_data()
            self.prodigy.train_model(epochs=50)
            self.prodigy.save_model(prodigy_model_path, prodigy_dims_path)
        
        # Initialize Llama model (Sara)
        llama_model_path = os.path.join(model_dir, "prodigy_sara.gguf")
        self.sara = SaraChatBot(llama_model_path)
        
        print("✅ Integrated system ready! Smart routing → Memory → Functions → Prodigy → Sara\n")

    def _init_memory(self):
        """Initialize memory storage"""
        if not os.path.exists(self.memory_file):
            base_memory = {
                "conversations": [],
                "user_preferences": {},
                "learned_facts": {},
                "personal_info": {},
                "last_interaction": None,
                "interaction_count": 0,
                "frequent_questions": {},
                "custom_responses": {},
                "query_patterns": {}  # Track which model works best for which queries
            }
            with open(self.memory_file, 'w') as f:
                json.dump(base_memory, f, indent=2)
            print("📝 Memory system initialized")

    def _update_memory(self, user_input, response, model_used):
        """Update memory with new interaction"""
        try:
            with open(self.memory_file, 'r') as f:
                memory = json.load(f)
            
            # Add new conversation entry
            conversation_entry = {
                "timestamp": time.time(),
                "datetime": time.strftime("%Y-%m-%d %H:%M:%S"),
                "user_input": user_input,
                "response": response,
                "model_used": model_used,
                "query_complexity": self.query_analyzer.analyze_complexity(user_input)
            }
            
            memory["conversations"].append(conversation_entry)
            memory["last_interaction"] = time.time()
            memory["interaction_count"] = memory.get("interaction_count", 0) + 1
            
            # Track query patterns for better routing
            self._update_query_patterns(user_input, model_used, memory)
            
            # Extract and store personal information
            self._extract_personal_info(user_input, memory)
            
            # Track frequent questions
            self._track_frequent_questions(user_input, memory)
            
            # Keep only last 200 conversations to prevent file from growing too large
            if len(memory["conversations"]) > 200:
                memory["conversations"] = memory["conversations"][-200:]
            
            with open(self.memory_file, 'w') as f:
                json.dump(memory, f, indent=2)
                
        except Exception as e:
            print(f"⚠️ Memory update failed: {e}")

    def _update_query_patterns(self, user_input, model_used, memory):
        """Update query patterns to improve routing decisions"""
        user_input_lower = user_input.lower()
        
        # Extract key words from query
        words = user_input_lower.translate(str.maketrans('', '', string.punctuation)).split()
        key_words = [word for word in words if len(word) > 3][:5]  # Take up to 5 key words
        
        for word in key_words:
            if word not in memory["query_patterns"]:
                memory["query_patterns"][word] = {}
            
            if model_used not in memory["query_patterns"][word]:
                memory["query_patterns"][word][model_used] = 0
            
            memory["query_patterns"][word][model_used] += 1

    def _get_best_model_for_query(self, user_input):
        """Determine the best model for this query based on historical patterns"""
        try:
            with open(self.memory_file, 'r') as f:
                memory = json.load(f)
            
            user_input_lower = user_input.lower()
            words = user_input_lower.translate(str.maketrans('', '', string.punctuation)).split()
            key_words = [word for word in words if len(word) > 3]
            
            model_scores = {"memory": 0, "function": 0, "prodigy": 0, "sara": 0}
            
            for word in key_words:
                if word in memory.get("query_patterns", {}):
                    patterns = memory["query_patterns"][word]
                    for model, count in patterns.items():
                        if model in model_scores:
                            model_scores[model] += count
            
            # Find the model with highest score
            best_model = max(model_scores, key=model_scores.get)
            best_score = model_scores[best_model]
            
            # Only use pattern if we have strong evidence (at least 3 matches)
            if best_score >= 3:
                return best_model
            
            return None  # Let normal routing decide
            
        except Exception as e:
            print(f"⚠️ Pattern analysis failed: {e}")
            return None

    def _extract_personal_info(self, user_input, memory):
        """Extract and store personal information from user input"""
        user_input_lower = user_input.lower()
        
        # Extract name
        name_patterns = [r"my name is (\w+)", r"call me (\w+)", r"i am (\w+)", r"i'm (\w+)"]
        for pattern in name_patterns:
            match = re.search(pattern, user_input_lower)
            if match:
                memory["personal_info"]["name"] = match.group(1).title()
                break
        
        # Extract location
        location_patterns = [r"i live in (\w+)", r"i'm from (\w+)", r"based in (\w+)"]
        for pattern in location_patterns:
            match = re.search(pattern, user_input_lower)
            if match:
                memory["personal_info"]["location"] = match.group(1).title()
                break
        
        # Extract preferences
        if "like" in user_input_lower or "prefer" in user_input_lower:
            if "music" in user_input_lower:
                memory["user_preferences"]["music"] = user_input
            if "food" in user_input_lower:
                memory["user_preferences"]["food"] = user_input
            if "color" in user_input_lower:
                memory["user_preferences"]["color"] = user_input

    def _track_frequent_questions(self, user_input, memory):
        """Track frequently asked questions"""
        question_words = ["what", "how", "why", "when", "where", "can you", "tell me"]
        
        if any(user_input.lower().startswith(word) for word in question_words):
            key = user_input.lower()[:50]  # Use first 50 chars as key
            memory["frequent_questions"][key] = memory["frequent_questions"].get(key, 0) + 1

    def _check_memory_for_response(self, user_input):
        """Check if we have a similar response in memory"""
        try:
            with open(self.memory_file, 'r') as f:
                memory = json.load(f)
            
            user_input_lower = user_input.lower()
            
            # Check custom responses first
            for pattern, response in memory.get("custom_responses", {}).items():
                if pattern in user_input_lower:
                    return response, "memory"
            
            # Check learned facts
            for fact, info in memory.get("learned_facts", {}).items():
                if fact in user_input_lower:
                    return f"I remember you told me: {info}", "memory"
            
            # Check personal info questions
            if "your name" in user_input_lower or "who are you" in user_input_lower:
                return "I'm Sara, your AI assistant!", "memory"
            
            if "my name" in user_input_lower:
                name = memory.get("personal_info", {}).get("name")
                if name:
                    return f"Your name is {name}.", "memory"
            
            # Check last 20 conversations for similar inputs
            for conv in memory.get("conversations", [])[-20:]:
                conv_input = conv.get("user_input", "").lower()
                # Use more sophisticated similarity check
                if self._calculate_similarity(user_input_lower, conv_input) > 0.8:
                    return conv.get("response"), "memory"
            
            return None, None
            
        except Exception as e:
            print(f"⚠️ Memory check failed: {e}")
            return None, None

    def _calculate_similarity(self, text1, text2):
        """Calculate similarity between two texts (simple version)"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)

    def process_message(self, user_input):
        """Process message through the complete pipeline with smart routing"""
        
        print(f"🔍 Analyzing query: '{user_input}'")
        
        # Step 0: Check if we should use Sara directly for complex questions
        if self.query_analyzer.should_use_sara_directly(user_input):
            print("🧠 Complex query detected - routing directly to Sara...", end="\r")
            sara_response = self.sara.generate(user_input)
            self._update_memory(user_input, sara_response, "sara_direct")
            return f"🤖 Sara: {sara_response}", "sara_direct"
        
        # Step 1: Check historical patterns for this type of query
        recommended_model = self._get_best_model_for_query(user_input)
        if recommended_model:
            print(f"📊 Historical pattern suggests using {recommended_model}...", end="\r")
        
        # Step 2: Check memory first
        print("🧠 Checking memory...", end="\r")
        memory_response, source = self._check_memory_for_response(user_input)
        if memory_response:
            self._update_memory(user_input, memory_response, "memory")
            return f"🤖 {memory_response}", "memory"
        
        # Step 3: Check function executor
        print("🔧 Checking function executor...", end="\r")
        function_response = self.function_executor.check_triggers(user_input)
        if function_response:
            self._update_memory(user_input, function_response, "function")
            return f"🤖 {function_response}", "function"
        
        # Step 4: Try Prodigy model (but with better filtering)
        print("🤔 Checking Prodigy model...", end="\r")
        prodigy_response, confidence = self.prodigy.process_message(user_input)
        
        # Only use Prodigy if high confidence AND not a complex question
        if prodigy_response and confidence > 0.8 and not self.query_analyzer.analyze_complexity(user_input):
            self._update_memory(user_input, prodigy_response, "prodigy")
            return f"🤖 Prodigy: {prodigy_response}", "prodigy"
        
        # Step 5: Fall back to Sara (Llama) model
        print("💭 Sara: Thinking...", end="\r")
        sara_response = self.sara.generate(user_input)
        self._update_memory(user_input, sara_response, "sara")
        return f"🤖 Sara: {sara_response}", "sara"

    def chat_loop(self):
        """Main chat loop with all models"""
        print("🌟 Hello! I'm Sara - your intelligent AI assistant.")
        print("🧠 Smart Routing → Memory → Functions → Prodigy → Sara")
        print("💡 I understand complex questions and route them appropriately!")
        print("📝 Type '/quit' to exit, '/memory' to see stats, '/analyze' to debug query routing\n")
        
        while True:
            try:
                user_input = input("👤 You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['/quit', '/exit', '/bye']:
                    print("\n👋 Sara: Thanks for chatting! I've saved our conversation.")
                    break
                
                if user_input.lower() == '/memory':
                    self._show_memory_stats()
                    continue
                
                if user_input.lower() == '/analyze':
                    self._analyze_query(user_input)
                    continue
                
                start_time = time.time()
                response, source = self.process_message(user_input)
                end_time = time.time()
                
                # Add source indicator with explanation
                source_icons = {
                    "memory": "🧠",
                    "function": "🔧", 
                    "prodigy": "📦",
                    "sara": "💭",
                    "sara_direct": "🚀"
                }
                
                source_explanations = {
                    "memory": " (from memory)",
                    "function": " (function execution)",
                    "prodigy": " (quick response)",
                    "sara": " (detailed analysis)",
                    "sara_direct": " (complex question - direct to Sara)"
                }
                
                print(f"{source_icons.get(source, '🤖')} {response}")
                print(f"⏱️  {end_time - start_time:.2f}s | Source: {source}{source_explanations.get(source, '')}\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Sara: Session saved. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                continue

    def _analyze_query(self, user_input):
        """Analyze how a query would be processed"""
        print(f"\n🔍 Query Analysis for: '{user_input}'")
        print(f"Complexity Score: {self.query_analyzer.analyze_complexity(user_input)}")
        print(f"Use Sara Directly: {self.query_analyzer.should_use_sara_directly(user_input)}")
        
        ambiguous_context = self.query_analyzer.resolve_ambiguity(user_input)
        if ambiguous_context:
            print("Ambiguity Resolution:")
            for resolution in ambiguous_context:
                print(f"  - {resolution}")
        
        recommended_model = self._get_best_model_for_query(user_input)
        if recommended_model:
            print(f"Historical Pattern: Use {recommended_model}")
        else:
            print("Historical Pattern: No strong pattern found")
        
        print()

    def _show_memory_stats(self):
        """Show memory statistics"""
        try:
            with open(self.memory_file, 'r') as f:
                memory = json.load(f)
            
            print("\n📊 Memory Statistics:")
            print(f"• Total Interactions: {memory.get('interaction_count', 0)}")
            print(f"• Conversations Stored: {len(memory.get('conversations', []))}")
            print(f"• Learned Facts: {len(memory.get('learned_facts', {}))}")
            print(f"• Query Patterns: {len(memory.get('query_patterns', {}))}")
            
            # Show model usage distribution
            model_usage = {}
            for conv in memory.get("conversations", []):
                model = conv.get("model_used", "unknown")
                model_usage[model] = model_usage.get(model, 0) + 1
            
            if model_usage:
                print("• Model Usage:")
                for model, count in model_usage.items():
                    print(f"  - {model}: {count} times")
            
            print()
            
        except Exception as e:
            print(f"❌ Could not load memory stats: {e}")

def main():
    # Check if required files exist
    if not os.path.exists("intents.json"):
        print("❌ intents.json not found! Creating example file...")
        # Create example intents file with better patterns
        example_intents = {
            "intents": [
                {
                    "tag": "greeting",
                    "patterns": ["hello", "hi", "hey", "good morning", "good afternoon"],
                    "responses": ["Hello! How can I help you?", "Hi there!", "Hey! What can I do for you?"]
                },
                {
                    "tag": "goodbye", 
                    "patterns": ["bye", "goodbye", "see you", "later"],
                    "responses": ["Goodbye!", "See you later!", "Have a great day!"]
                },
                {
                    "tag": "thanks",
                    "patterns": ["thank you", "thanks", "appreciate it"],
                    "responses": ["You're welcome!", "Happy to help!", "Anytime!"]
                },
                {
                    "tag": "simple_questions",
                    "patterns": ["how are you", "what's up", "how is it going"],
                    "responses": ["I'm doing well, thank you!", "All systems operational!", "Great! How can I help you?"]
                }
            ]
        }
        with open("intents.json", 'w') as f:
            json.dump(example_intents, f, indent=2)
        print("✅ Created example intents.json")
    
    if not os.path.exists(os.path.join("models", "prodigy_sara.gguf")):
        print("❌ estop.gguf not found in models folder!")
        print("💡 Please download the model and place it in the models/ directory")
        return
    
    try:
        # Initialize and start the integrated system
        chat_system = IntegratedChatSystem()
        chat_system.chat_loop()
        
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        print("💡 Make sure all dependencies are installed")

if __name__ == "__main__":
    main()