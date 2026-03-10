import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import random

class ParticleSwarmOptimization:
    """Particle Swarm Optimization for feature selection"""
    
    def __init__(self, n_particles=30, max_iter=100, w=0.7, c1=2.0, c2=2.0):
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w = w  # inertia weight
        self.c1 = c1  # cognitive parameter
        self.c2 = c2  # social parameter
        self.best_score = -np.inf
        self.best_position = None
        self.best_features = None
        self.history = []
    
    def optimize(self, X, y, classifier=None, cv=5):
        """Run PSO optimization for feature selection"""
        n_features = X.shape[1]
        
        # Initialize particles
        particles = np.random.random((self.n_particles, n_features))
        velocities = np.zeros((self.n_particles, n_features))
        
        # Initialize personal bests
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(self.n_particles, -np.inf)
        
        # Global best
        global_best_position = None
        global_best_score = -np.inf
        
        # Default classifier if none provided
        if classifier is None:
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        
        print(f"Starting PSO optimization with {self.n_particles} particles for {self.max_iter} iterations...")
        
        for iteration in range(self.max_iter):
            for i in range(self.n_particles):
                # Convert particle position to binary feature selection
                selected_features = particles[i] > 0.5
                
                if not np.any(selected_features):
                    # Ensure at least one feature is selected
                    selected_features[np.random.randint(n_features)] = True
                
                # Evaluate fitness
                score = self._evaluate_fitness(X, y, selected_features, classifier, cv)
                
                # Update personal best
                if score > personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best_positions[i] = particles[i].copy()
                
                # Update global best
                if score > global_best_score:
                    global_best_score = score
                    global_best_position = particles[i].copy()
                    self.best_features = selected_features.copy()
                    self.best_score = score
                
                print(f"Iteration {iteration + 1}, Particle {i + 1}: Score = {score:.4f}, Features = {np.sum(selected_features)}")
            
            # Update velocities and positions
            for i in range(self.n_particles):
                r1, r2 = random.random(), random.random()
                
                # Update velocity
                velocities[i] = (self.w * velocities[i] + 
                                self.c1 * r1 * (personal_best_positions[i] - particles[i]) +
                                self.c2 * r2 * (global_best_position - particles[i]))
                
                # Update position
                particles[i] += velocities[i]
                
                # Keep particles in bounds [0, 1]
                particles[i] = np.clip(particles[i], 0, 1)
            
            # Store history
            self.history.append(global_best_score)
            
            if (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}: Best Score = {global_best_score:.4f}, "
                      f"Best Features = {np.sum(self.best_features)}")
        
        self.best_position = global_best_position
        print(f"\nOptimization completed!")
        print(f"Best Score: {self.best_score:.4f}")
        print(f"Number of Selected Features: {np.sum(self.best_features)}")
        
        return self.best_features, self.best_score
    
    def _evaluate_fitness(self, X, y, selected_features, classifier, cv):
        """Evaluate fitness using cross-validation"""
        X_selected = X[:, selected_features]
        
        try:
            scores = cross_val_score(classifier, X_selected, y, cv=cv, scoring='accuracy')
            return np.mean(scores)
        except:
            return -np.inf
    
    def get_selected_feature_indices(self):
        """Get indices of selected features"""
        if self.best_features is None:
            raise ValueError("Optimization not completed yet")
        return np.where(self.best_features)[0]
    
    def transform_data(self, X):
        """Transform data using selected features"""
        if self.best_features is None:
            raise ValueError("Optimization not completed yet")
        return X[:, self.best_features]

class AdaptivePSO(ParticleSwarmOptimization):
    """Adaptive PSO with dynamic parameter adjustment"""
    
    def __init__(self, n_particles=30, max_iter=100, w_max=0.9, w_min=0.4, c1_max=2.5, c1_min=0.5, c2_max=2.5, c2_min=0.5):
        super().__init__(n_particles, max_iter)
        self.w_max = w_max
        self.w_min = w_min
        self.c1_max = c1_max
        self.c1_min = c1_min
        self.c2_max = c2_max
        self.c2_min = c2_min
    
    def optimize(self, X, y, classifier=None, cv=5):
        """Run adaptive PSO optimization"""
        n_features = X.shape[1]
        
        # Initialize particles
        particles = np.random.random((self.n_particles, n_features))
        velocities = np.zeros((self.n_particles, n_features))
        
        # Initialize personal bests
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(self.n_particles, -np.inf)
        
        # Global best
        global_best_position = None
        global_best_score = -np.inf
        
        if classifier is None:
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        
        print(f"Starting Adaptive PSO optimization...")
        
        for iteration in range(self.max_iter):
            # Update parameters adaptively
            progress = iteration / self.max_iter
            
            # Linear decrease for inertia weight
            self.w = self.w_max - (self.w_max - self.w_min) * progress
            
            # Linear decrease for c1, linear increase for c2
            self.c1 = self.c1_max - (self.c1_max - self.c1_min) * progress
            self.c2 = self.c2_min + (self.c2_max - self.c2_min) * progress
            
            for i in range(self.n_particles):
                # Convert particle position to binary feature selection
                selected_features = particles[i] > 0.5
                
                if not np.any(selected_features):
                    selected_features[np.random.randint(n_features)] = True
                
                # Evaluate fitness
                score = self._evaluate_fitness(X, y, selected_features, classifier, cv)
                
                # Update personal best
                if score > personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best_positions[i] = particles[i].copy()
                
                # Update global best
                if score > global_best_score:
                    global_best_score = score
                    global_best_position = particles[i].copy()
                    self.best_features = selected_features.copy()
                    self.best_score = score
            
            # Update velocities and positions
            for i in range(self.n_particles):
                r1, r2 = random.random(), random.random()
                
                velocities[i] = (self.w * velocities[i] + 
                                self.c1 * r1 * (personal_best_positions[i] - particles[i]) +
                                self.c2 * r2 * (global_best_position - particles[i]))
                
                particles[i] += velocities[i]
                particles[i] = np.clip(particles[i], 0, 1)
            
            self.history.append(global_best_score)
            
            if (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}: w={self.w:.3f}, c1={self.c1:.3f}, c2={self.c2:.3f}")
                print(f"Best Score: {global_best_score:.4f}, Features: {np.sum(self.best_features)}")
        
        self.best_position = global_best_position
        print(f"\nAdaptive PSO completed!")
        print(f"Best Score: {self.best_score:.4f}")
        print(f"Number of Selected Features: {np.sum(self.best_features)}")
        
        return self.best_features, self.best_score

def evaluate_feature_selection(X, y, selected_features, classifier=None, test_size=0.2, random_state=42):
    """Evaluate the performance of feature selection"""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    
    if classifier is None:
        classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X[:, selected_features], y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Train classifier
    classifier.fit(X_train, y_train)
    
    # Make predictions
    y_pred = classifier.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Feature Selection Evaluation:")
    print(f"Selected Features: {np.sum(selected_features)} out of {X.shape[1]}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return accuracy, classification_report(y_test, y_pred, output_dict=True)
