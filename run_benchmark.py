# run_benchmark.py
import sys
import os
import traceback
from app import IntegratedChatSystem
from benchmark import run_complete_benchmark

def main():
    print("🚀 Chat System Benchmark Runner")
    print("=" * 40)
    
    # Get iterations from command line or use default
    iterations = 2
    if len(sys.argv) > 1:
        try:
            iterations = int(sys.argv[1])
        except ValueError:
            print("❌ Invalid iteration count. Using default: 2")
    
    print(f"🔄 Running benchmark with {iterations} iterations per query")
    
    try:
        # Initialize the chat system
        print("🔄 Initializing chat system...")
        chat_system = IntegratedChatSystem()
        
        # Run complete benchmark
        print("🎯 Starting benchmark...")
        benchmark = run_complete_benchmark(chat_system, iterations=iterations)
        
        print(f"\n🎉 Benchmark completed! Check the 'benchmark_results' folder for:")
        print("   • Raw data (JSON)")
        print("   • Summary statistics (JSON)") 
        print("   • Visualizations (PNG)")
        print("   • Comprehensive report (TXT)")
        
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        print("Detailed traceback:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()