# Urban Air Quality & Health Risk Prediction with AI

This project applies artificial intelligence and machine learning techniques to address an urban air quality optimization problem. The goal is to build, optimize, and evaluate predictive models that forecast air quality levels and associated health risks.

The work focuses on implementing and optimizing ensemble learning models with advanced hyperparameter tuning and regularization techniques to ensure reliable, real-world applicability.

---

## Features

- **AI Model Implementation**: Developed predictive models for air quality and health risk forecasting.  
- **Algorithm Evaluation**: Researched and assessed multiple algorithms, ultimately implementing **Random Forest Regression** and **Gradient Boosting Regression**.  
- **Hyperparameter Optimization**: Applied **Grid Search CV** and **Randomized Search CV** to improve model performance.  
- **Regularization**: Added constraints such as limiting tree depth and increasing minimum leaf samples to prevent overfitting.  
- **Performance Metrics**: Evaluated models with metrics including **RMSE** and **R²** to analyze predictive accuracy and generalization.  

---

## Optimization Techniques

### Hyperparameter Tuning
- **Grid Search CV**: Exhaustive search across parameter grids (tree depth, number of trees, samples per split/leaf).  
- **Randomized Search CV**: Faster, randomized sampling of parameter combinations to find promising ranges.  

### Ensemble Learning
- **Random Forest**: Reduces variance through averaging multiple decision trees built from bootstrapped samples.  
- **Gradient Boosting**: Sequentially builds trees, correcting residual errors at each step to minimize bias.  

### Regularization
- **Max Depth Constraint**: Prevents trees from becoming overly complex.  
- **Minimum Samples per Leaf**: Enforces generalization by requiring more samples before creating new leaves.  

---

## Results
The optimized models demonstrated strong predictive performance, balancing accuracy and generalization while mitigating overfitting. Random Forest offered robust variance reduction, while Gradient Boosting improved bias handling, making both suitable for real-world forecasting tasks.  
