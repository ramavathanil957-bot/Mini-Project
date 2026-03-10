import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import joblib

class MLClassifier:
    """Machine Learning Classifier with multiple algorithms"""
    
    def __init__(self, classifier_type='random_forest'):
        self.classifier_type = classifier_type
        self.classifier = None
        self.is_trained = False
        self._build_classifier()
    
    def _build_classifier(self):
        """Build the specified classifier"""
        if self.classifier_type == 'random_forest':
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        
        elif self.classifier_type == 'svm':
            self.classifier = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            )
        
        elif self.classifier_type == 'gradient_boosting':
            self.classifier = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            )
        
        elif self.classifier_type == 'xgboost':
            self.classifier = xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                n_jobs=-1
            )
        
        elif self.classifier_type == 'knn':
            self.classifier = KNeighborsClassifier(
                n_neighbors=5,
                weights='distance'
            )
        
        elif self.classifier_type == 'logistic_regression':
            self.classifier = LogisticRegression(
                random_state=42,
                max_iter=1000,
                n_jobs=-1
            )
        
        elif self.classifier_type == 'naive_bayes':
            self.classifier = GaussianNB()
        
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
    
    def train(self, X_train, y_train):
        """Train the classifier"""
        print(f"Training {self.classifier_type} classifier...")
        self.classifier.fit(X_train, y_train)
        self.is_trained = True
        print("Training completed!")
    
    def predict(self, X_test):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Classifier not trained yet!")
        return self.classifier.predict(X_test)
    
    def predict_proba(self, X_test):
        """Get prediction probabilities"""
        if not self.is_trained:
            raise ValueError("Classifier not trained yet!")
        return self.classifier.predict_proba(X_test)
    
    def evaluate(self, X_test, y_test, class_names=None):
        """Evaluate the classifier"""
        if not self.is_trained:
            raise ValueError("Classifier not trained yet!")
        
        # Make predictions
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{self.classifier_type.upper()} Classifier Results:")
        print(f"Accuracy: {accuracy:.4f}")
        
        print(f"\nClassification Report:")
        if class_names is not None:
            print(classification_report(y_test, y_pred, target_names=class_names))
        else:
            print(classification_report(y_test, y_pred))
        
        return accuracy, classification_report(y_test, y_pred, output_dict=True), y_proba
    
    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation"""
        scores = cross_val_score(self.classifier, X, y, cv=cv, scoring='accuracy')
        print(f"\nCross-validation scores for {self.classifier_type}:")
        print(f"Mean Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        return scores
    
    def hyperparameter_tuning(self, X_train, y_train, param_grid=None, cv=5):
        """Perform hyperparameter tuning using GridSearchCV"""
        if param_grid is None:
            param_grid = self._get_default_param_grid()
        
        print(f"Performing hyperparameter tuning for {self.classifier_type}...")
        
        grid_search = GridSearchCV(
            self.classifier, 
            param_grid, 
            cv=cv, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Update classifier with best parameters
        self.classifier = grid_search.best_estimator_
        self.is_trained = True
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_params_, grid_search.best_score_
    
    def _get_default_param_grid(self):
        """Get default parameter grid for each classifier"""
        if self.classifier_type == 'random_forest':
            return {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            }
        
        elif self.classifier_type == 'svm':
            return {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'kernel': ['rbf', 'linear']
            }
        
        elif self.classifier_type == 'gradient_boosting':
            return {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        
        elif self.classifier_type == 'xgboost':
            return {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 0.9, 1.0]
            }
        
        elif self.classifier_type == 'knn':
            return {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            }
        
        elif self.classifier_type == 'logistic_regression':
            return {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        
        else:
            return {}
    
    def save_model(self, filepath):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Classifier not trained yet!")
        
        joblib.dump({
            'classifier': self.classifier,
            'classifier_type': self.classifier_type,
            'is_trained': self.is_trained
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        data = joblib.load(filepath)
        self.classifier = data['classifier']
        self.classifier_type = data['classifier_type']
        self.is_trained = data['is_trained']
        print(f"Model loaded from {filepath}")

class EnsembleClassifier:
    """Ensemble of multiple classifiers"""
    
    def __init__(self, classifiers=None, voting='soft'):
        if classifiers is None:
            classifiers = [
                MLClassifier('random_forest'),
                MLClassifier('svm'),
                MLClassifier('gradient_boosting'),
                MLClassifier('xgboost')
            ]
        
        self.classifiers = classifiers
        self.voting = voting
        self.is_trained = False
    
    def train(self, X_train, y_train):
        """Train all classifiers"""
        print("Training ensemble classifiers...")
        
        for classifier in self.classifiers:
            classifier.train(X_train, y_train)
        
        self.is_trained = True
        print("Ensemble training completed!")
    
    def predict(self, X_test):
        """Make ensemble predictions"""
        if not self.is_trained:
            raise ValueError("Ensemble not trained yet!")
        
        if self.voting == 'hard':
            # Hard voting - majority vote
            predictions = np.array([clf.predict(X_test) for clf in self.classifiers])
            return np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)
        
        else:
            # Soft voting - average probabilities
            probabilities = np.array([clf.predict_proba(X_test) for clf in self.classifiers])
            avg_probabilities = np.mean(probabilities, axis=0)
            return np.argmax(avg_probabilities, axis=1)
    
    def predict_proba(self, X_test):
        """Get ensemble prediction probabilities"""
        if not self.is_trained:
            raise ValueError("Ensemble not trained yet!")
        
        probabilities = np.array([clf.predict_proba(X_test) for clf in self.classifiers])
        return np.mean(probabilities, axis=0)
    
    def evaluate(self, X_test, y_test, class_names=None):
        """Evaluate the ensemble"""
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nENSEMBLE CLASSIFIER RESULTS:")
        print(f"Voting Method: {self.voting}")
        print(f"Accuracy: {accuracy:.4f}")
        
        print(f"\nClassification Report:")
        if class_names is not None:
            print(classification_report(y_test, y_pred, target_names=class_names))
        else:
            print(classification_report(y_test, y_pred))
        
        return accuracy, classification_report(y_test, y_pred, output_dict=True), y_proba
    
    def get_individual_scores(self, X_test, y_test):
        """Get individual classifier scores"""
        scores = {}
        
        for classifier in self.classifiers:
            accuracy, _, _ = classifier.evaluate(X_test, y_test)
            scores[classifier.classifier_type] = accuracy
        
        return scores

def compare_classifiers(X_train, X_test, y_train, y_test, class_names=None):
    """Compare multiple classifiers"""
    classifier_types = [
        'random_forest',
        'svm', 
        'gradient_boosting',
        'xgboost',
        'knn',
        'logistic_regression',
        'naive_bayes'
    ]
    
    results = {}
    
    print("Comparing different classifiers...")
    print("=" * 50)
    
    for clf_type in classifier_types:
        print(f"\nTraining {clf_type}...")
        classifier = MLClassifier(clf_type)
        classifier.train(X_train, y_train)
        accuracy, report, _ = classifier.evaluate(X_test, y_test, class_names)
        results[clf_type] = {
            'accuracy': accuracy,
            'report': report
        }
    
    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    print("\n" + "=" * 50)
    print("CLASSIFIER COMPARISON SUMMARY:")
    print("=" * 50)
    
    for clf_type, result in sorted_results:
        print(f"{clf_type:20}: {result['accuracy']:.4f}")
    
    return results
