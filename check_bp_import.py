
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

try:
    from routes.pycaret_pipeline_routes import pycaret_pipeline_bp
    print("SUCCESS: Blueprint imported.")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
