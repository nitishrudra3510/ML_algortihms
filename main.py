"""
Main Script for Machine Learning Algorithms Project
==================================================

This script demonstrates all the implemented machine learning algorithms
including supervised learning, unsupervised learning, and ensemble methods.

Run this script to see all algorithms in action with comprehensive
explanations, visualizations, and comparisons.
"""

import sys
import os
import time

def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 80)
    print(f" {title} ".center(80, "="))
    print("=" * 80)

def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'-' * 60}")
    print(f" {title} ".center(60, "-"))
    print("-" * 60)

def main():
    """Main function to run all algorithms."""
    print_header("MACHINE LEARNING ALGORITHMS PROJECT")
    print("Welcome to the comprehensive Machine Learning Algorithms tutorial!")
    print("This project demonstrates various ML algorithms implemented from scratch")
    print("and using scikit-learn, with detailed explanations and visualizations.")
    
    # Add parent directory to path
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    
    print_section("SUPERVISED LEARNING ALGORITHMS")
    
    # 1. Linear Regression
    print("\n1. Linear Regression")
    print("   - From scratch implementation using Gradient Descent")
    print("   - Scikit-learn implementation")
    print("   - Cost history visualization and residual analysis")
    
    try:
        from algorithms.supervised.linear_regression import demonstrate_linear_regression
        print("   ✓ Linear Regression module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading Linear Regression: {e}")
    
    # 2. Logistic Regression
    print("\n2. Logistic Regression")
    print("   - From scratch implementation using Gradient Descent")
    print("   - Scikit-learn implementation")
    print("   - Decision boundaries and probability contours")
    
    try:
        from algorithms.supervised.logistic_regression import demonstrate_logistic_regression
        print("   ✓ Logistic Regression module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading Logistic Regression: {e}")
    
    # 3. Decision Trees
    print("\n3. Decision Trees")
    print("   - From scratch CART algorithm implementation")
    print("   - Scikit-learn implementation")
    print("   - Tree visualization and feature importance")
    
    try:
        from algorithms.supervised.decision_trees import demonstrate_decision_trees
        print("   ✓ Decision Trees module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading Decision Trees: {e}")
    
    # 4. k-Nearest Neighbors
    print("\n4. k-Nearest Neighbors (kNN)")
    print("   - From scratch implementation with multiple distance metrics")
    print("   - Scikit-learn implementation")
    print("   - Decision boundaries and k-value analysis")
    
    try:
        from algorithms.supervised.k_nearest_neighbors import demonstrate_knn
        print("   ✓ k-Nearest Neighbors module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading k-Nearest Neighbors: {e}")
    
    # 5. Naive Bayes
    print("\n5. Naive Bayes")
    print("   - Gaussian and Multinomial Naive Bayes from scratch")
    print("   - Scikit-learn implementation")
    print("   - Decision boundaries and feature analysis")
    
    try:
        from algorithms.supervised.naive_bayes import demonstrate_naive_bayes
        print("   ✓ Naive Bayes module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading Naive Bayes: {e}")
    
    # 6. Support Vector Machines
    print("\n6. Support Vector Machines (SVM)")
    print("   - From scratch implementation with linear and RBF kernels")
    print("   - Scikit-learn implementation")
    print("   - Decision boundaries and support vectors")
    
    try:
        from algorithms.supervised.support_vector_machines import demonstrate_svm
        print("   ✓ Support Vector Machines module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading Support Vector Machines: {e}")
    
    print_section("UNSUPERVISED LEARNING ALGORITHMS")
    
    # 7. K-Means Clustering
    print("\n7. K-Means Clustering")
    print("   - From scratch implementation")
    print("   - Scikit-learn implementation")
    print("   - Elbow method and silhouette analysis")
    
    try:
        from algorithms.unsupervised.k_means_clustering import demonstrate_kmeans
        print("   ✓ K-Means Clustering module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading K-Means Clustering: {e}")
    
    # 8. Hierarchical Clustering
    print("\n8. Hierarchical Clustering")
    print("   - From scratch implementation with multiple linkage methods")
    print("   - Scikit-learn implementation")
    print("   - Dendrogram visualization")
    
    try:
        from algorithms.unsupervised.hierarchical_clustering import demonstrate_hierarchical_clustering
        print("   ✓ Hierarchical Clustering module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading Hierarchical Clustering: {e}")
    
    # 9. Principal Component Analysis
    print("\n9. Principal Component Analysis (PCA)")
    print("   - From scratch implementation using eigenvalue decomposition")
    print("   - Scikit-learn implementation")
    print("   - Scree plot and explained variance analysis")
    
    try:
        from algorithms.unsupervised.principal_component_analysis import demonstrate_pca
        print("   ✓ Principal Component Analysis module loaded successfully")
    except ImportError as e:
        print(f"   ✗ Error loading Principal Component Analysis: {e}")
    
    print_section("ENSEMBLE METHODS")
    
    # 10. Random Forest
    print("\n10. Random Forest")
    print("    - From scratch implementation with bootstrap sampling")
    print("    - Scikit-learn implementation")
    print("    - Feature importance and ensemble analysis")
    
    try:
        from algorithms.ensemble.random_forest import demonstrate_random_forest
        print("    ✓ Random Forest module loaded successfully")
    except ImportError as e:
        print(f"    ✗ Error loading Random Forest: {e}")
    
    # 11. Gradient Boosting
    print("\n11. Gradient Boosting")
    print("    - From scratch implementation with weak learners")
    print("    - Scikit-learn implementation")
    print("    - Loss convergence and parameter analysis")
    
    try:
        from algorithms.ensemble.gradient_boosting import demonstrate_gradient_boosting
        print("    ✓ Gradient Boosting module loaded successfully")
    except ImportError as e:
        print(f"    ✗ Error loading Gradient Boosting: {e}")
    
    # 12. Bagging
    print("\n12. Bagging (Bootstrap Aggregating)")
    print("    - From scratch implementation with multiple base estimators")
    print("    - Scikit-learn implementation")
    print("    - Ensemble diversity analysis")
    
    try:
        from algorithms.ensemble.bagging import demonstrate_bagging
        print("    ✓ Bagging module loaded successfully")
    except ImportError as e:
        print(f"    ✗ Error loading Bagging: {e}")
    
    print_section("RUNNING ALGORITHM DEMONSTRATIONS")
    
    # Ask user which algorithms to run
    print("\nWhich algorithms would you like to demonstrate?")
    print("Options:")
    print("1.  All algorithms (may take a while)")
    print("2.  Supervised Learning only")
    print("3.  Unsupervised Learning only")
    print("4.  Ensemble Methods only")
    print("5.  Individual algorithm selection")
    print("6.  Exit")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-6): ").strip()
            
            if choice == '1':
                run_all_algorithms()
                break
            elif choice == '2':
                run_supervised_algorithms()
                break
            elif choice == '3':
                run_unsupervised_algorithms()
                break
            elif choice == '4':
                run_ensemble_algorithms()
                break
            elif choice == '5':
                run_individual_algorithms()
                break
            elif choice == '6':
                print("\nExiting. Thank you for using the ML Algorithms project!")
                break
            else:
                print("Invalid choice. Please enter a number between 1 and 6.")
        except KeyboardInterrupt:
            print("\n\nExiting. Thank you for using the ML Algorithms project!")
            break
        except Exception as e:
            print(f"Error: {e}")
            print("Please try again.")

def run_all_algorithms():
    """Run demonstrations for all algorithms."""
    print_header("RUNNING ALL ALGORITHMS")
    print("This will demonstrate all implemented algorithms.")
    print("Note: This may take a considerable amount of time.")
    
    algorithms = [
        ("Linear Regression", "algorithms.supervised.linear_regression", "demonstrate_linear_regression"),
        ("Logistic Regression", "algorithms.supervised.logistic_regression", "demonstrate_logistic_regression"),
        ("Decision Trees", "algorithms.supervised.decision_trees", "demonstrate_decision_trees"),
        ("k-Nearest Neighbors", "algorithms.supervised.k_nearest_neighbors", "demonstrate_knn"),
        ("Naive Bayes", "algorithms.supervised.naive_bayes", "demonstrate_naive_bayes"),
        ("Support Vector Machines", "algorithms.supervised.support_vector_machines", "demonstrate_svm"),
        ("K-Means Clustering", "algorithms.unsupervised.k_means_clustering", "demonstrate_kmeans"),
        ("Hierarchical Clustering", "algorithms.unsupervised.hierarchical_clustering", "demonstrate_hierarchical_clustering"),
        ("Principal Component Analysis", "algorithms.unsupervised.principal_component_analysis", "demonstrate_pca"),
        ("Random Forest", "algorithms.ensemble.random_forest", "demonstrate_random_forest"),
        ("Gradient Boosting", "algorithms.ensemble.gradient_boosting", "demonstrate_gradient_boosting"),
        ("Bagging", "algorithms.ensemble.bagging", "demonstrate_bagging")
    ]
    
    for name, module_path, func_name in algorithms:
        try:
            print(f"\n{'='*60}")
            print(f"Running {name}...")
            print(f"{'='*60}")
            
            # Import and run the demonstration
            module = __import__(module_path, fromlist=[func_name])
            func = getattr(module, func_name)
            
            start_time = time.time()
            func()
            end_time = time.time()
            
            print(f"\n{name} completed in {end_time - start_time:.2f} seconds")
            
            # Ask if user wants to continue
            if name != algorithms[-1][0]:  # Not the last algorithm
                response = input(f"\nContinue to next algorithm? (y/n): ").strip().lower()
                if response not in ['y', 'yes']:
                    print("Stopping algorithm demonstrations.")
                    break
            
        except Exception as e:
            print(f"Error running {name}: {e}")
            print("Continuing to next algorithm...")
            continue

def run_supervised_algorithms():
    """Run demonstrations for supervised learning algorithms."""
    print_header("RUNNING SUPERVISED LEARNING ALGORITHMS")
    
    algorithms = [
        ("Linear Regression", "algorithms.supervised.linear_regression", "demonstrate_linear_regression"),
        ("Logistic Regression", "algorithms.supervised.logistic_regression", "demonstrate_logistic_regression"),
        ("Decision Trees", "algorithms.supervised.decision_trees", "demonstrate_decision_trees"),
        ("k-Nearest Neighbors", "algorithms.supervised.k_nearest_neighbors", "demonstrate_knn"),
        ("Naive Bayes", "algorithms.supervised.naive_bayes", "demonstrate_naive_bayes"),
        ("Support Vector Machines", "algorithms.supervised.support_vector_machines", "demonstrate_svm")
    ]
    
    run_algorithm_list(algorithms, "Supervised Learning")

def run_unsupervised_algorithms():
    """Run demonstrations for unsupervised learning algorithms."""
    print_header("RUNNING UNSUPERVISED LEARNING ALGORITHMS")
    
    algorithms = [
        ("K-Means Clustering", "algorithms.unsupervised.k_means_clustering", "demonstrate_kmeans"),
        ("Hierarchical Clustering", "algorithms.unsupervised.hierarchical_clustering", "demonstrate_hierarchical_clustering"),
        ("Principal Component Analysis", "algorithms.unsupervised.principal_component_analysis", "demonstrate_pca")
    ]
    
    run_algorithm_list(algorithms, "Unsupervised Learning")

def run_ensemble_algorithms():
    """Run demonstrations for ensemble methods."""
    print_header("RUNNING ENSEMBLE METHODS")
    
    algorithms = [
        ("Random Forest", "algorithms.ensemble.random_forest", "demonstrate_random_forest"),
        ("Gradient Boosting", "algorithms.ensemble.gradient_boosting", "demonstrate_gradient_boosting"),
        ("Bagging", "algorithms.ensemble.bagging", "demonstrate_bagging")
    ]
    
    run_algorithm_list(algorithms, "Ensemble Methods")

def run_algorithm_list(algorithms, category_name):
    """Run a list of algorithms."""
    print(f"This will demonstrate {category_name} algorithms.")
    
    for name, module_path, func_name in algorithms:
        try:
            print(f"\n{'='*60}")
            print(f"Running {name}...")
            print(f"{'='*60}")
            
            # Import and run the demonstration
            module = __import__(module_path, fromlist=[func_name])
            func = getattr(module, func_name)
            
            start_time = time.time()
            func()
            end_time = time.time()
            
            print(f"\n{name} completed in {end_time - start_time:.2f} seconds")
            
            # Ask if user wants to continue
            if name != algorithms[-1][0]:  # Not the last algorithm
                response = input(f"\nContinue to next algorithm? (y/n): ").strip().lower()
                if response not in ['y', 'yes']:
                    print("Stopping algorithm demonstrations.")
                    break
            
        except Exception as e:
            print(f"Error running {name}: {e}")
            print("Continuing to next algorithm...")
            continue

def run_individual_algorithms():
    """Allow user to select individual algorithms to run."""
    print_header("INDIVIDUAL ALGORITHM SELECTION")
    
    algorithms = {
        "1": ("Linear Regression", "algorithms.supervised.linear_regression", "demonstrate_linear_regression"),
        "2": ("Logistic Regression", "algorithms.supervised.logistic_regression", "demonstrate_logistic_regression"),
        "3": ("Decision Trees", "algorithms.supervised.decision_trees", "demonstrate_decision_trees"),
        "4": ("k-Nearest Neighbors", "algorithms.supervised.k_nearest_neighbors", "demonstrate_knn"),
        "5": ("Naive Bayes", "algorithms.supervised.naive_bayes", "demonstrate_naive_bayes"),
        "6": ("Support Vector Machines", "algorithms.supervised.support_vector_machines", "demonstrate_svm"),
        "7": ("K-Means Clustering", "algorithms.unsupervised.k_means_clustering", "demonstrate_kmeans"),
        "8": ("Hierarchical Clustering", "algorithms.unsupervised.hierarchical_clustering", "demonstrate_hierarchical_clustering"),
        "9": ("Principal Component Analysis", "algorithms.unsupervised.principal_component_analysis", "demonstrate_pca"),
        "10": ("Random Forest", "algorithms.ensemble.random_forest", "demonstrate_random_forest"),
        "11": ("Gradient Boosting", "algorithms.ensemble.gradient_boosting", "demonstrate_gradient_boosting"),
        "12": ("Bagging", "algorithms.ensemble.bagging", "demonstrate_bagging")
    }
    
    print("Available algorithms:")
    for key, (name, _, _) in algorithms.items():
        print(f"  {key}. {name}")
    
    print("\nEnter the numbers of algorithms you want to run (comma-separated)")
    print("Example: 1,3,5 or 'all' for all algorithms")
    
    try:
        choice = input("Your selection: ").strip().lower()
        
        if choice == 'all':
            run_all_algorithms()
            return
        
        # Parse user selection
        selected_numbers = [num.strip() for num in choice.split(',')]
        selected_algorithms = []
        
        for num in selected_numbers:
            if num in algorithms:
                selected_algorithms.append(algorithms[num])
            else:
                print(f"Invalid selection: {num}")
        
        if selected_algorithms:
            print(f"\nRunning {len(selected_algorithms)} selected algorithms...")
            run_algorithm_list(selected_algorithms, "Selected")
        else:
            print("No valid algorithms selected.")
            
    except KeyboardInterrupt:
        print("\nSelection cancelled.")
    except Exception as e:
        print(f"Error in selection: {e}")

if __name__ == "__main__":
    main()
