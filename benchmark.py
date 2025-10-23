# benchmark.py
import time
import json
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime
import seaborn as sns
from typing import List, Dict, Any
import os

class ChatBenchmark:
    """Benchmarking system for the integrated chat application"""
    
    def __init__(self, chat_system, results_dir="benchmark_results"):
        self.chat_system = chat_system
        self.results_dir = results_dir
        self.benchmark_data = []
        
        # Create results directory
        os.makedirs(results_dir, exist_ok=True)
        
        # Test queries categorized by type
        self.test_queries = {
            "simple_greetings": [
                "hello", "hi there", "good morning", "hey", "what's up?"
            ],
            "simple_questions": [
                "what time is it?", "tell me a joke", "what's the weather?",
                "how are you?", "who are you?"
            ],
            "complex_explanations": [
                "explain quantum physics", "describe how photosynthesis works",
                "what is the theory of relativity?", "how do computers work?",
                "explain the concept of machine learning"
            ],
            "functional_requests": [
                "calculate 15 * 24 + 30", "what's 2+2?", "set a timer for 5 minutes",
                "remind me to call mom", "add milk to my shopping list"
            ],
            "memory_based": [
                "what's my name?", "where do I live?", "what music do I like?",
                "remember that I love pizza", "my name is John"
            ],
            "ambiguous_queries": [
                "what is the principal?", "I went to the bank", "let's go on a date",
                "the spring is beautiful", "I need a break"
            ]
        }

    def run_benchmark(self, iterations: int = 3, save_results: bool = True):
        """Run comprehensive benchmark tests"""
        print("🚀 Starting Chat System Benchmark...")
        print(f"📊 Testing {len(self.test_queries)} query categories")
        print(f"🔄 Running {iterations} iterations per query\n")
        
        all_results = []
        
        for category, queries in self.test_queries.items():
            print(f"🔍 Testing category: {category}")
            
            for query in queries:
                for iteration in range(iterations):
                    print(f"  Testing: '{query}' (iteration {iteration + 1})".ljust(80), end="\r")
                    
                    try:
                        # Measure performance
                        start_time = time.time()
                        response, source = self.chat_system.process_message(query)
                        end_time = time.time()
                        
                        # Calculate metrics
                        response_time = end_time - start_time
                        response_length = len(response) if response else 0
                        
                        # Store results
                        result = {
                            "timestamp": datetime.now().isoformat(),
                            "category": category,
                            "query": query,
                            "iteration": iteration + 1,
                            "response_time": float(response_time),  # Ensure float
                            "response_length": int(response_length),  # Ensure int
                            "model_used": str(source),  # Ensure string
                            "query_complexity": bool(self.chat_system.query_analyzer.analyze_complexity(query)),  # Ensure bool
                            "sara_direct": bool(self.chat_system.query_analyzer.should_use_sara_directly(query))  # Ensure bool
                        }
                        
                        all_results.append(result)
                        
                    except Exception as e:
                        print(f"  ❌ Error processing '{query}': {e}")
                        # Add error result
                        error_result = {
                            "timestamp": datetime.now().isoformat(),
                            "category": category,
                            "query": query,
                            "iteration": iteration + 1,
                            "response_time": 0.0,
                            "response_length": 0,
                            "model_used": "error",
                            "query_complexity": False,
                            "sara_direct": False,
                            "error": str(e)
                        }
                        all_results.append(error_result)
                    
                    # Small delay between queries to avoid overwhelming the system
                    time.sleep(0.1)
            
            print(f"✅ Completed category: {category}".ljust(80))
        
        self.benchmark_data = all_results
        
        if save_results:
            self.save_results()
        
        return all_results

    def save_results(self):
        """Save benchmark results to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save raw data
        raw_data_file = os.path.join(self.results_dir, f"benchmark_raw_{timestamp}.json")
        with open(raw_data_file, 'w') as f:
            json.dump(self.benchmark_data, f, indent=2, default=self._json_serializer)
        
        # Save summary statistics
        summary_file = os.path.join(self.results_dir, f"benchmark_summary_{timestamp}.json")
        summary = self.generate_summary_statistics()
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=self._json_serializer)
        
        print(f"💾 Results saved to {self.results_dir}")

    def _json_serializer(self, obj):
        """Custom JSON serializer for handling non-serializable objects"""
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (pd.Timestamp)):
            return obj.isoformat()
        else:
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    def generate_summary_statistics(self) -> Dict[str, Any]:
        """Generate comprehensive summary statistics"""
        if not self.benchmark_data:
            return {}
        
        df = pd.DataFrame(self.benchmark_data)
        
        # Convert numpy types to native Python types for JSON serialization
        summary = {
            "overall": {
                "total_queries": int(len(df)),
                "total_categories": int(len(df['category'].unique())),
                "total_iterations": int(df['iteration'].max()),
                "benchmark_timestamp": datetime.now().isoformat()
            },
            "response_times": {
                "mean": float(df['response_time'].mean()),
                "median": float(df['response_time'].median()),
                "std": float(df['response_time'].std()),
                "min": float(df['response_time'].min()),
                "max": float(df['response_time'].max()),
                "p95": float(df['response_time'].quantile(0.95))
            },
            "model_usage": {str(k): int(v) for k, v in df['model_used'].value_counts().items()},
            "category_stats": {},
            "performance_by_category": {},
            "routing_accuracy": self.calculate_routing_accuracy(df)
        }
        
        # Category-specific statistics
        for category in df['category'].unique():
            category_data = df[df['category'] == category]
            summary['category_stats'][str(category)] = {
                "query_count": int(len(category_data)),
                "avg_response_time": float(category_data['response_time'].mean()),
                "model_distribution": {str(k): int(v) for k, v in category_data['model_used'].value_counts().items()}
            }
        
        # Performance by model
        for model in df['model_used'].unique():
            model_data = df[df['model_used'] == model]
            summary['performance_by_category'][str(model)] = {
                "avg_response_time": float(model_data['response_time'].mean()),
                "usage_count": int(len(model_data)),
                "avg_response_length": float(model_data['response_length'].mean())
            }
        
        return summary

    def calculate_routing_accuracy(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate routing accuracy based on query complexity"""
        correct_routing = 0
        total_queries = len(df)
        
        for _, row in df.iterrows():
            query = row['query']
            model_used = row['model_used']
            is_complex = self.chat_system.query_analyzer.should_use_sara_directly(query)
            
            # Define correct routing logic
            if is_complex and model_used in ['sara', 'sara_direct']:
                correct_routing += 1
            elif not is_complex and model_used in ['memory', 'function', 'prodigy']:
                correct_routing += 1
        
        accuracy = (correct_routing / total_queries) * 100 if total_queries > 0 else 0
        
        return {
            "correct_routing": int(correct_routing),
            "total_queries": int(total_queries),
            "accuracy_percentage": float(accuracy)
        }

    def generate_visualizations(self):
        """Generate comprehensive visualizations of benchmark results"""
        if not self.benchmark_data:
            print("❌ No benchmark data available. Run benchmark first.")
            return
        
        print("📈 Generating visualizations...")
        
        df = pd.DataFrame(self.benchmark_data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Chat System Benchmark Results', fontsize=16, fontweight='bold')
        
        # 1. Response Time by Category
        self._plot_response_time_by_category(df, axes[0, 0])
        
        # 2. Model Usage Distribution
        self._plot_model_usage(df, axes[0, 1])
        
        # 3. Response Time Distribution
        self._plot_response_time_distribution(df, axes[0, 2])
        
        # 4. Routing Accuracy
        self._plot_routing_accuracy(df, axes[1, 0])
        
        # 5. Performance by Model
        self._plot_performance_by_model(df, axes[1, 1])
        
        # 6. Query Complexity Analysis
        self._plot_complexity_analysis(df, axes[1, 2])
        
        plt.tight_layout()
        
        # Save the main visualization
        viz_file = os.path.join(self.results_dir, f"benchmark_visualization_{timestamp}.png")
        plt.savefig(viz_file, dpi=300, bbox_inches='tight')
        print(f"🖼️  Main visualization saved: {viz_file}")
        
        # Generate additional detailed plots
        self._generate_detailed_plots(df, timestamp)
        
        plt.show()

    def _plot_response_time_by_category(self, df: pd.DataFrame, ax):
        """Plot response times by query category"""
        category_times = df.groupby('category')['response_time'].mean().sort_values()
        
        bars = ax.barh(range(len(category_times)), category_times.values)
        ax.set_yticks(range(len(category_times)))
        ax.set_yticklabels([str(x) for x in category_times.index])
        ax.set_xlabel('Average Response Time (seconds)')
        ax.set_title('Response Time by Query Category')
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{width:.2f}s', ha='left', va='center')

    def _plot_model_usage(self, df: pd.DataFrame, ax):
        """Plot model usage distribution"""
        model_counts = df['model_used'].value_counts()
        
        wedges, texts, autotexts = ax.pie(model_counts.values, labels=model_counts.index, 
                                         autopct='%1.1f%%', startangle=90)
        ax.set_title('Model Usage Distribution')
        
        # Improve aesthetics
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

    def _plot_response_time_distribution(self, df: pd.DataFrame, ax):
        """Plot response time distribution"""
        ax.hist(df['response_time'], bins=20, alpha=0.7, edgecolor='black')
        ax.axvline(df['response_time'].mean(), color='red', linestyle='--', 
                  label=f'Mean: {df["response_time"].mean():.2f}s')
        ax.axvline(df['response_time'].median(), color='green', linestyle='--', 
                  label=f'Median: {df["response_time"].median():.2f}s')
        ax.set_xlabel('Response Time (seconds)')
        ax.set_ylabel('Frequency')
        ax.set_title('Response Time Distribution')
        ax.legend()

    def _plot_routing_accuracy(self, df: pd.DataFrame, ax):
        """Plot routing accuracy analysis"""
        routing_stats = self.calculate_routing_accuracy(df)
        
        categories = ['Correct Routing', 'Incorrect Routing']
        values = [
            routing_stats['correct_routing'],
            routing_stats['total_queries'] - routing_stats['correct_routing']
        ]
        colors = ['#2ecc71', '#e74c3c']
        
        bars = ax.bar(categories, values, color=colors)
        ax.set_ylabel('Number of Queries')
        ax.set_title(f'Routing Accuracy: {routing_stats["accuracy_percentage"]:.1f}%')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom')

    def _plot_performance_by_model(self, df: pd.DataFrame, ax):
        """Plot performance metrics by model"""
        model_performance = df.groupby('model_used').agg({
            'response_time': 'mean',
            'response_length': 'mean'
        }).reset_index()
        
        x = range(len(model_performance))
        width = 0.35
        
        # Response time bars
        bars1 = ax.bar(x, model_performance['response_time'], width, 
                      label='Avg Response Time (s)', alpha=0.8)
        
        # Response length bars (secondary axis)
        ax2 = ax.twinx()
        bars2 = ax2.bar([i + width for i in x], model_performance['response_length'], width,
                       label='Avg Response Length', color='orange', alpha=0.8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('Response Time (seconds)')
        ax2.set_ylabel('Response Length (characters)')
        ax.set_xticks([i + width/2 for i in x])
        ax.set_xticklabels([str(x) for x in model_performance['model_used']], rotation=45)
        ax.set_title('Performance Metrics by Model')
        
        # Combine legends
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    def _plot_complexity_analysis(self, df: pd.DataFrame, ax):
        """Plot query complexity vs response time"""
        complexity_groups = df.groupby('query_complexity')['response_time'].mean()
        
        ax.bar(complexity_groups.index, complexity_groups.values, 
               color=['skyblue' if not x else 'coral' for x in complexity_groups.index])
        ax.set_xlabel('Query Complexity')
        ax.set_ylabel('Average Response Time (seconds)')
        ax.set_title('Response Time vs Query Complexity')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Simple', 'Complex'])

    def _generate_detailed_plots(self, df: pd.DataFrame, timestamp: str):
        """Generate additional detailed visualizations"""
        
        # 1. Response time trends by iteration
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        for category in df['category'].unique():
            category_data = df[df['category'] == category]
            avg_times = category_data.groupby('iteration')['response_time'].mean()
            plt.plot(avg_times.index, avg_times.values, marker='o', label=str(category))
        plt.xlabel('Iteration')
        plt.ylabel('Average Response Time (s)')
        plt.title('Response Time Trends by Category')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 2. Model usage by category
        plt.subplot(2, 2, 2)
        model_by_category = pd.crosstab(df['category'], df['model_used'])
        model_by_category.plot(kind='bar', ax=plt.gca())
        plt.xlabel('Query Category')
        plt.ylabel('Count')
        plt.title('Model Usage by Category')
        plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        
        # 3. Response time box plot by model
        plt.subplot(2, 2, 3)
        df.boxplot(column='response_time', by='model_used', ax=plt.gca())
        plt.title('Response Time Distribution by Model')
        plt.suptitle('')  # Remove automatic title
        plt.xticks(rotation=45)
        
        # 4. Heatmap of category vs model performance
        plt.subplot(2, 2, 4)
        heatmap_data = df.pivot_table(values='response_time', 
                                    index='category', 
                                    columns='model_used', 
                                    aggfunc='mean')
        sns.heatmap(heatmap_data, annot=True, cmap='YlOrRd', fmt='.2f', 
                   cbar_kws={'label': 'Avg Response Time (s)'})
        plt.title('Performance Heatmap: Category vs Model')
        plt.tight_layout()
        
        detailed_file = os.path.join(self.results_dir, f"detailed_analysis_{timestamp}.png")
        plt.savefig(detailed_file, dpi=300, bbox_inches='tight')
        print(f"📊 Detailed analysis saved: {detailed_file}")

    def generate_report(self):
        """Generate a comprehensive benchmark report"""
        if not self.benchmark_data:
            print("❌ No benchmark data available. Run benchmark first.")
            return
        
        summary = self.generate_summary_statistics()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        report = f"""
🤖 CHAT SYSTEM BENCHMARK REPORT
{'=' * 50}
Generated: {timestamp}
Total Queries: {summary['overall']['total_queries']}
Query Categories: {summary['overall']['total_categories']}
Iterations: {summary['overall']['total_iterations']}

📊 PERFORMANCE SUMMARY
{'─' * 30}
Average Response Time: {summary['response_times']['mean']:.3f}s
Median Response Time: {summary['response_times']['median']:.3f}s
Fastest Response: {summary['response_times']['min']:.3f}s
Slowest Response: {summary['response_times']['max']:.3f}s
95th Percentile: {summary['response_times']['p95']:.3f}s

🎯 ROUTING ACCURACY
{'─' * 30}
Accuracy: {summary['routing_accuracy']['accuracy_percentage']:.1f}%
Correct Routings: {summary['routing_accuracy']['correct_routing']}
Total Queries: {summary['routing_accuracy']['total_queries']}

🤖 MODEL USAGE DISTRIBUTION
{'─' * 30}
"""
        
        for model, count in summary['model_usage'].items():
            percentage = (count / summary['overall']['total_queries']) * 100
            report += f"{model}: {count} queries ({percentage:.1f}%)\n"
        
        report += f"\n📈 CATEGORY PERFORMANCE\n{'─' * 30}\n"
        for category, stats in summary['category_stats'].items():
            report += f"{category}:\n"
            report += f"  • Queries: {stats['query_count']}\n"
            report += f"  • Avg Time: {stats['avg_response_time']:.3f}s\n"
            report += f"  • Models: {', '.join(stats['model_distribution'].keys())}\n"
        
        report += f"\n⚡ MODEL PERFORMANCE\n{'─' * 30}\n"
        for model, stats in summary['performance_by_category'].items():
            report += f"{model}:\n"
            report += f"  • Avg Time: {stats['avg_response_time']:.3f}s\n"
            report += f"  • Usage: {stats['usage_count']} queries\n"
            report += f"  • Avg Response Length: {stats['avg_response_length']:.1f} chars\n"
        
        # Print report to console
        print(report)
        
        # Save report to file
        report_file = os.path.join(self.results_dir, f"benchmark_report_{timestamp.replace(':', '').replace(' ', '_')}.txt")
        with open(report_file, 'w') as f:
            f.write(report)
        
        print(f"📄 Full report saved: {report_file}")
        return report

def run_complete_benchmark(chat_system, iterations: int = 3):
    """Convenience function to run complete benchmark suite"""
    benchmark = ChatBenchmark(chat_system)
    
    print("🎯 Starting Complete Benchmark Suite")
    print("=" * 50)
    
    # Run benchmark tests
    results = benchmark.run_benchmark(iterations=iterations)
    
    # Generate report
    benchmark.generate_report()
    
    # Create visualizations
    benchmark.generate_visualizations()
    
    print("✅ Benchmark completed successfully!")
    return benchmark

if __name__ == "__main__":
    # Example usage
    from app import IntegratedChatSystem
    
    # Initialize your chat system
    print("Initializing chat system for benchmarking...")
    chat_system = IntegratedChatSystem()
    
    # Run benchmark
    benchmark = run_complete_benchmark(chat_system, iterations=2)