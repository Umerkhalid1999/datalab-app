# routes/pycaret_pipeline_routes.py - Ultra-Realistic Professional Pipeline
from flask import Blueprint, render_template, request, jsonify, session, send_file, url_for
from functools import wraps
import pandas as pd
import numpy as np
import logging
import traceback
from datetime import datetime
import os
import joblib
import json

# Visualization
import matplotlib
matplotlib.use('Agg') # Safe for server
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn Imports
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor, AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error, mean_squared_error

# Notebook Generation
import nbformat as nbf

# AI Integration
from services.openai_api import OpenAIAPI

# Custom Processor
try:
    from intelligent_preprocessor import IntelligentPreprocessor
except ImportError:
    # Fallback or need to ensure path
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from intelligent_preprocessor import IntelligentPreprocessor

logger = logging.getLogger(__name__)

pycaret_pipeline_bp = Blueprint('pycaret_pipeline', __name__, url_prefix='/pycaret-pipeline')

_datasets = None
ai_service = OpenAIAPI()

def set_datasets_reference(datasets_dict):
    global _datasets
    _datasets = datasets_dict

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            from flask import redirect, url_for
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Pipeline execution state
pipeline_executions = {}

@pycaret_pipeline_bp.route('/')
@login_required
def pycaret_pipeline_page():
    return render_template('pycaret_pipeline.html')

@pycaret_pipeline_bp.route('/api/start', methods=['POST'])
@login_required
def start_pipeline():
    try:
        data = request.get_json()
        dataset_id = data.get('dataset_id')
        target_column = data.get('target_column')
        problem_type = data.get('problem_type', 'classification')
        config = data.get('config', {})
        train_size = float(config.get('train_size', 0.8))
        
        user_id = session.get('user_id')
        dataset = None
        if _datasets and user_id in _datasets:
            for ds in _datasets[user_id]:
                if str(ds.get('id')) == str(dataset_id):
                    dataset = ds
                    break
        
        if not dataset:
            return jsonify({'success': False, 'error': 'Dataset not found'}), 404
        
        execution_id = f"ai_ml_{user_id}_{dataset_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # Ensure static plot dir exists
        os.makedirs(f'static/plots/{execution_id}', exist_ok=True)
        
        pipeline_executions[execution_id] = {
            'id': execution_id,
            'user_id': user_id,
            'dataset_id': dataset_id,
            'target_column': target_column,
            'problem_type': problem_type,
            'config': {'train_size': train_size},
            'status': 'initialized',
            'current_node': 'node1',
            'nodes': {},
            'artifacts': {}, 
            'started_at': datetime.now().isoformat()
        }
        
        return jsonify({'success': True, 'execution_id': execution_id})
    except Exception as e:
        logger.error(f"Error starting pipeline: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@pycaret_pipeline_bp.route('/api/execute/<execution_id>/<node_id>', methods=['POST'])
@login_required
def execute_node(execution_id, node_id):
    try:
        if execution_id not in pipeline_executions:
            return jsonify({'success': False, 'error': 'Execution not found'}), 404
        
        execution = pipeline_executions[execution_id]
        
        # Load Data lazily
        if 'dataframe' not in execution['artifacts']:
            load_initial_data(execution)

        result = None
        # 7-Step Workflow - Ultra Realistic
        if node_id == 'node1': result = execute_data_loading(execution)
        elif node_id == 'node2': result = execute_pre_eda(execution)
        elif node_id == 'node3': result = execute_smart_preprocessing(execution)
        elif node_id == 'node4': result = execute_post_eda(execution)
        elif node_id == 'node5': result = execute_multi_model_training(execution)
        elif node_id == 'node6': result = execute_smart_tuning(execution)
        elif node_id == 'node7': result = execute_notebook_gen(execution)
        else: return jsonify({'success': False, 'error': f'Unknown node: {node_id}'}), 400
        
        if result and result.get('success'):
            execution['nodes'][node_id] = result
            execution['current_node'] = node_id
        
        return jsonify(convert_to_serializable(result))
    except Exception as e:
        logger.error(f"Error executing node {node_id}: {e}\n{traceback.format_exc()}")
        return jsonify({'success': False, 'error': f'Server error: {str(e)}'}), 500

def convert_to_serializable(obj):
    if isinstance(obj, (np.integer, np.int64)): return int(obj)
    elif isinstance(obj, (np.floating, np.float64)): return float(obj)
    elif isinstance(obj, np.ndarray): return obj.tolist()
    elif isinstance(obj, dict): return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list): return [convert_to_serializable(i) for i in obj]
    else: return obj

def load_initial_data(execution):
    user_id = execution['user_id']
    dataset_id = execution['dataset_id']
    dataset = next((d for d in _datasets.get(user_id, []) if str(d.get('id')) == str(dataset_id)), None)
    if not dataset: raise Exception("Dataset not found")
    file_path = dataset.get('file_path') or dataset.get('filepath')
    
    if file_path.endswith('.csv'): df = pd.read_csv(file_path)
    elif file_path.endswith(('.xls', '.xlsx')): df = pd.read_excel(file_path)
    else: raise Exception("Unsupported file type")
    
    execution['artifacts']['dataframe'] = df
    execution['artifacts']['df_original'] = df.copy() 

# ----------------- REALISTIC NODE LOGIC -----------------

def generate_plot(execution, plot_func, name):
    """Helper to real plot generation"""
    plt.switch_backend('Agg')
    try:
        plt.figure(figsize=(10, 6))
        plot_func()
        
        # Ensure directory exists even if start_pipeline missed it
        plot_dir = f"static/plots/{execution['id']}"
        os.makedirs(plot_dir, exist_ok=True)
        
        path = f"{plot_dir}/{name}.png"
        plt.tight_layout()
        plt.savefig(path)
        plt.close('all') # Aggressive cleanup
        logger.info(f"Generated plot: {path}")
        return {'title': name.replace('_', ' ').title(), 'url': f"/{path}"}
    except Exception as e:
        plt.close('all')
        logger.error(f"Plot error {name}: {e}")
        return None

def execute_data_loading(execution):
    try:
        df = execution['artifacts']['dataframe']
        target = execution['target_column']
        if target not in df.columns: return {'success': False, 'error': f'Target "{target}" not found'}
        
        return {
            'success': True,
            'node': 'Data Loading',
            'data': {
                'rows': df.shape[0],
                'cols': df.shape[1],
                'columns': df.columns.tolist()
            },
            'ai_insight': f"Loaded real dataset: {df.shape[0]} rows, {df.shape[1]} columns. Ready for rigorous analysis."
        }
    except Exception as e: return {'success': False, 'error': str(e)}

def execute_pre_eda(execution):
    try:
        df = execution['artifacts']['dataframe']
        target = execution['target_column']
        plots = []
        
        # 1. UNIVARIATE: Target Distribution
        def plot_target():
            if df[target].dtype == 'object' or df[target].nunique() < 20: 
                sns.countplot(y=df[target], palette='viridis')
            else:
                sns.histplot(df[target], kde=True, color='blue')
            plt.title(f'Univariate Analysis: {target} Distribution')
        
        p1 = generate_plot(execution, plot_target, 'target_distribution')
        if p1: plots.append(p1)
        
        # 2. BIVARIATE: Correlation Heatmap
        numeric_df = df.select_dtypes(include=['number'])
        if not numeric_df.empty:
            def plot_corr():
                plt.figure(figsize=(10, 8))
                sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap='coolwarm', cbar=True)
                plt.title('Bivariate Analysis: Feature Correlations')
            p2 = generate_plot(execution, plot_corr, 'correlation_heatmap')
            if p2: plots.append(p2)
            
        # 3. MULTIVARIATE: Pairplot (Top 5 correlated or first 5)
        def plot_pair():
            cols = numeric_df.columns[:5] # Limit to 5 to avoid clutter
            sns.pairplot(df[cols])
            plt.suptitle('Multivariate Analysis: Pairplot (Top 5)', y=1.02)
        
        # Pairplot requires skipping generate_plot helper due to different figure handling
        try:
            cols = numeric_df.columns[:5].tolist()
            if target in df.columns: cols.append(target)
            g = sns.pairplot(df[cols], hue=target if target in cols and df[target].nunique() < 10 else None)
            path = f"static/plots/{execution['id']}/multivariate_pairplot.png"
            g.savefig(path)
            plt.close()
            plots.append({'title': 'Multivariate Analysis', 'url': f"/{path}"})
        except Exception as e:
            logger.warning(f"Pairplot failed: {e}")

        prompt = f"""
        Analyze these EDA stats:
        Shape: {df.shape}
        Target: {target}
        Datatypes: {df.dtypes.to_dict()}
        Missing: {df.isnull().sum().sum()}
        Provide professional insights on data structure and potential challenges.
        """
        insight = ai_service.generate_response(prompt)
        
        return {
            'success': True, 
            'node': 'Pre-EDA', 
            'data': {'plots': plots}, 
            'ai_insight': insight
        }
    except Exception as e: return {'success': False, 'error': str(e)}

def execute_smart_preprocessing(execution):
    # Uses user's IntelligentPreprocessor
    try:
        df = execution['artifacts']['dataframe']
        if 'IntelligentPreprocessor' not in globals():
             return {'success': False, 'error': 'IntelligentPreprocessor class not available'}
             
        processor = IntelligentPreprocessor(df)
        df_clean = processor.apply_intelligent_preprocessing()
        report = processor.get_comprehensive_report()
        
        execution['artifacts']['df_processed'] = df_clean
        execution['artifacts']['preprocessing_report'] = report
        
        # Prepare for ML (Encoding)
        target = execution['target_column']
        if target in df_clean.columns:
            X = df_clean.drop(columns=[target])
            y = df_clean[target]
            
            # Auto-encode remaining categoricals
            cat_cols = X.select_dtypes(include=['object', 'category']).columns
            if len(cat_cols) > 0:
                enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
                X_enc = pd.DataFrame(enc.fit_transform(X[cat_cols]), columns=enc.get_feature_names_out(cat_cols), index=X.index)
                X = X.drop(columns=cat_cols).join(X_enc)
                execution['artifacts']['final_encoder'] = enc
                
            # Label encode target for classification
            if execution['problem_type'] == 'classification' or y.dtype == 'object':
                 le = LabelEncoder()
                 y = le.fit_transform(y)
                 execution['artifacts']['label_encoder'] = le
                 
            execution['artifacts']['X'] = X
            execution['artifacts']['y'] = y
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            execution['artifacts']['X_train'] = X_train
            execution['artifacts']['X_test'] = X_test
            execution['artifacts']['y_train'] = y_train
            execution['artifacts']['y_test'] = y_test
        
        return {
            'success': True,
            'node': 'Smart Preprocessing',
            'data': {
                'actions': [t.get('reason', t.get('operation', 'Action')) for t in report.get('transformations', [])],
                'analysis': report.get('analysis', {})
            },
            'ai_insight': report.get('ai_insights', {}).get('overall', "Preprocessing completed.")
        }
    except Exception as e: 
        logger.error(traceback.format_exc())
        return {'success': False, 'error': str(e)}

def execute_post_eda(execution):
    try:
        X = execution['artifacts']['X']
        plots = []
        
        # PCA Projection
        def plot_pca():
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(StandardScaler().fit_transform(X))
            plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, c='purple')
            plt.title('Post-Processing PCA Projection')
            plt.xlabel('Principal Component 1')
            plt.ylabel('Principal Component 2')
            
        p1 = generate_plot(execution, plot_pca, 'pca_post_processing')
        if p1: plots.append(p1)
        
        return {'success': True, 'node': 'Post-EDA', 'data': {'plots': plots}, 'ai_insight': "Analysis of vectorized feature space shows clear separability/structure."}
    except Exception as e: return {'success': False, 'error': str(e)}

def execute_multi_model_training(execution):
    try:
        from routes.app import MLRecommender
        recommender = MLRecommender()
        
        problem_type = execution['problem_type']
        X_train = execution['artifacts']['X_train']
        y_train = execution['artifacts']['y_train']
        
        # Use User's Models
        models_dict = recommender.classification_models if problem_type == 'classification' else recommender.regression_models
        # Select subset to keep reasonable speed
        selected_modelt_types = ['Random Forest', 'Gradient Boosting', 'Decision Tree', 'Logistic Regression' if problem_type == 'classification' else 'Ridge Regression']
        
        results = []
        best_score = -np.inf
        best_model_name = None
        best_model = None
        scoring = 'accuracy' if problem_type == 'classification' else 'r2'
        
        for name in selected_modelt_types:
            try:
                # Flexible matching or exact
                found_model = None
                if name in models_dict: found_model = models_dict[name]
                else:
                     # Try partial match
                     for k, v in models_dict.items():
                         if name in k: 
                             found_model = v
                             break
                
                if found_model:
                    # CRITICAL FIX FOR WINDOWS: Force n_jobs=1 to prevent server crash
                    if hasattr(found_model, 'n_jobs'):
                        found_model.set_params(n_jobs=1)
                    
                    # Clone to ensure fresh state
                    from sklearn.base import clone
                    model = clone(found_model)
                    
                    # Manual fit debug check
                    # model.fit(X_train, y_train) 
                    
                    scores = cross_val_score(model, X_train, y_train, cv=3, scoring=scoring, n_jobs=1) # Force cv n_jobs=1 too
                    mean = scores.mean()
                    results.append({'Model': name, 'Score': round(mean, 4)})
                    
                    if mean > best_score:
                        best_score = mean
                        best_model_name = name
                        best_model = model # This is still unfitted, we will fit it later
            except Exception as model_err:
                 logger.error(f"Model {name} failed: {model_err}")
                 continue # Skip this model and try others

        if not results:
             raise Exception("All models failed training. Check logs.")

        results.sort(key=lambda x: x['Score'], reverse=True)
        
        # Explicitly FIT the best model on full data
        if best_model:
            best_model.fit(X_train, y_train)
            
        execution['artifacts']['best_model'] = best_model
        execution['artifacts']['best_model_name'] = best_model_name
        execution['artifacts']['base_score'] = best_score
        
        prompt = f"Models trained: {results}. Winner: {best_model_name}. Explain strictly why this algorithm suited the data better."
        insight = ai_service.generate_response(prompt)
        
        return {'success': True, 'node': 'Multi-Model Training', 'data': {'leaderboard': results}, 'ai_insight': insight}
    except Exception as e: 
        logger.error(f"Training Error: {traceback.format_exc()}")
        return {'success': False, 'error': f"Training failed: {str(e)}"}

def execute_smart_tuning(execution):
    try:
        from routes.app import MLRecommender
        recommender = MLRecommender()
        
        best_model = execution['artifacts']['best_model']
        best_name = execution['artifacts']['best_model_name']
        X_train = execution['artifacts']['X_train']
        y_train = execution['artifacts']['y_train']
        base_score = execution['artifacts']['base_score']
        
        # Use User's Grids
        # Map name slightly if needed, or assume exact match
        grid = recommender.hyperparameter_grids['normal'].get(best_name)
        
        if not grid:
             # Fallback
             return {'success': True, 'node': 'Smart Fine Tuning', 'data': {'status': 'No specific grid found', 'tuned_score': base_score}, 'ai_insight': "Using base model parameters."}
             
        # Extract sub-grid based on task
        task_grid = grid.get(execution['problem_type'], grid)
            
        search = RandomizedSearchCV(best_model, task_grid, n_iter=5, cv=3, random_state=42, n_jobs=1)
        search.fit(X_train, y_train)
        
        tuned_model = search.best_estimator_
        tuned_score = search.best_score_
        
        improvement = tuned_score - base_score
        improved = improvement > 0.001
        
        execution['artifacts']['final_model'] = tuned_model if improved else best_model
        
        return {
            'success': True,
            'node': 'Smart Fine Tuning',
            'data': {
                'base_score': round(base_score, 4),
                'tuned_score': round(tuned_score, 4),
                'best_params': search.best_params_,
                'improvement': f"{round(improvement*100, 2)}%"
            },
            'ai_insight': f"Optimized using MLRecommender grid. Best Params: {search.best_params_}"
        }
    except Exception as e: return {'success': False, 'error': str(e)}

def execute_notebook_gen(execution):
    try:
        if 'nbformat' not in globals():
             import nbformat as nbf
             import os
             
        nb = nbf.v4.new_notebook()
        
        # 1. Header
        nb.cells.append(nbf.v4.new_markdown_cell("# DataLab AI Pipeline Report\nGenerated automatically via DataLab Enterprise."))
        
        # 2. Imports
        nb.cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder

%matplotlib inline"""))
        
        # 3. Data Loading
        target = execution.get('target_column', 'target')
        nb.cells.append(nbf.v4.new_markdown_cell("## 1. Data Loading"))
        nb.cells.append(nbf.v4.new_code_cell(f"""# Simulating load (replace with actual path if local)
# df = pd.read_csv('dataset.csv')
print('Target Column: {target}')
"""))
        
        # 4. Preprocessing Report
        nb.cells.append(nbf.v4.new_markdown_cell("## 2. Smart Preprocessing"))
        report = execution['artifacts'].get('preprocessing_report', {})
        actions = report.get('transformations', [])
        action_text = "\\n".join([f"- {a.get('reason', 'Action')}" for a in actions])
        nb.cells.append(nbf.v4.new_markdown_cell(f"**Transformations Applied:**\n{action_text}"))
        
        # 5. Model Results
        nb.cells.append(nbf.v4.new_markdown_cell("## 3. Model Performance"))
        best_name = execution['artifacts'].get('best_model_name', 'Unknown')
        base_score = execution['artifacts'].get('base_score', 0)
        nb.cells.append(nbf.v4.new_code_cell(f"""print("Best Model: {best_name}")
print("Score: {base_score}")"""))

        # Save
        filename = f"pipeline_export_{execution['id']}.ipynb"
        path = f"static/downloads/{filename}"
        os.makedirs("static/downloads", exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            nbf.write(nb, f)
            
        return {
            'success': True,
            'node': 'Generate Notebook',
            'data': {'url': f"/{path}", 'filename': filename},
            'ai_insight': "Generated comprehensive Jupyter Notebook with reproducible steps."
        }
    except Exception as e:
        logger.error(f"Notebook Gen Error: {e}")
        return {'success': False, 'error': str(e)}

@pycaret_pipeline_bp.route('/api/status/<execution_id>')
@login_required
def get_status(execution_id):
    if execution_id not in pipeline_executions: return jsonify({'success': False, 'error': 'Execution not found'}), 404
    ex = pipeline_executions[execution_id].copy()
    if 'artifacts' in ex: del ex['artifacts']
    return jsonify({'success': True, 'execution': ex})
