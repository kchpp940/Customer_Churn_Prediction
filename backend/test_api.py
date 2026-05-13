import os
import sys
import subprocess
import json
import pickle
import pytest

SAMPLE_INPUT = {
    "tenure": 12,
    "monthly_charges": 79.99,
    "contract": "Month-to-month",
    "gender": "Female",
    "senior_citizen": 0,
    "partner": "Yes",
    "dependents": "No",
    "internet_service": "Fiber optic",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "services_list": ["Online Security", "Tech Support"]
}

TEST_SCRIPT_WITH_MODEL = '''
import os
import sys
import json
import pickle

sys.path.insert(0, os.environ['TEST_BASE_DIR'])
sys.path.insert(0, os.environ['TEST_FIXTURE_DIR'])

from fake_model_fixture import FakeModel
os.environ['MODEL_PATH'] = os.environ['TEST_MODEL_PATH']

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

health_resp = client.get('/health')
health_data = health_resp.json()

sample_input = __SAMPLE_INPUT__

predict_resp = client.post('/predict', json=sample_input)
predict_data = predict_resp.json()

result = {
    'health': {
        'status_code': health_resp.status_code,
        'body': health_data
    },
    'predict': {
        'status_code': predict_resp.status_code,
        'body': predict_data
    }
}

print(json.dumps(result))
'''

TEST_SCRIPT_WITHOUT_MODEL = '''
import os
import sys
import json

sys.path.insert(0, os.environ['TEST_BASE_DIR'])
os.environ['MODEL_PATH'] = os.environ['TEST_MODEL_PATH']

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

health_resp = client.get('/health')
health_data = health_resp.json()

sample_input = __SAMPLE_INPUT__

predict_resp = client.post('/predict', json=sample_input)
predict_data = predict_resp.json()

result = {
    'health': {
        'status_code': health_resp.status_code,
        'body': health_data
    },
    'predict': {
        'status_code': predict_resp.status_code,
        'body': predict_data
    }
}

print(json.dumps(result))
'''


def run_in_subprocess(script, model_path, fixture_dir=None):
    env = os.environ.copy()
    env['TEST_BASE_DIR'] = '/Users/pkcha/Customer_Churn_Prediction/backend'
    env['TEST_MODEL_PATH'] = model_path
    if fixture_dir:
        env['TEST_FIXTURE_DIR'] = str(fixture_dir)
    
    script = script.replace('__SAMPLE_INPUT__', json.dumps(SAMPLE_INPUT))
    
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True,
        text=True,
        cwd='/Users/pkcha/Customer_Churn_Prediction/backend',
        env=env
    )
    
    print("=== STDOUT ===")
    print(result.stdout)
    if result.stderr:
        print("=== STDERR ===")
        print(result.stderr)
    
    for line in result.stdout.strip().split('\n'):
        line = line.strip()
        if line.startswith('{'):
            return json.loads(line)
    raise RuntimeError(f"No JSON output found")


def test_model_loaded_scenario(tmp_path):
    fixture_dir = tmp_path / 'fixture'
    fixture_dir.mkdir()
    
    fixture_py = fixture_dir / 'fake_model_fixture.py'
    fixture_py.write_text('''
import numpy as np
import pandas as pd

class FakeModel:
    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            n = len(X)
        else:
            n = 1
        result = np.zeros((n, 2))
        result[:, 0] = 0.3
        result[:, 1] = 0.7
        return result
''')
    
    sys.path.insert(0, str(fixture_dir))
    from fake_model_fixture import FakeModel
    fake_model = FakeModel()
    
    fake_model_path = tmp_path / 'fake_model.pkl'
    with open(fake_model_path, 'wb') as f:
        pickle.dump(fake_model, f)
    
    result = run_in_subprocess(TEST_SCRIPT_WITH_MODEL, str(fake_model_path), fixture_dir)
    
    assert result['health']['status_code'] == 200
    health = result['health']['body']
    assert health['status'] == 'ok'
    assert health['model_loaded'] == True
    assert health['model_path'] == str(fake_model_path)
    assert 'load_error' not in health
    
    assert result['predict']['status_code'] == 200
    predict = result['predict']['body']
    assert 'prediction' in predict
    assert 'probability' in predict
    assert predict['prediction'] in ['Yes', 'No']
    assert 0 <= predict['probability'] <= 1


def test_model_missing_scenario():
    result = run_in_subprocess(TEST_SCRIPT_WITHOUT_MODEL, '/nonexistent/model.pkl')
    
    assert result['health']['status_code'] == 200
    health = result['health']['body']
    assert health['status'] == 'ok'
    assert health['model_loaded'] == False
    assert health['model_path'] == '/nonexistent/model.pkl'
    assert 'load_error' in health
    
    assert result['predict']['status_code'] == 503
    predict = result['predict']['body']
    assert 'detail' in predict
    detail = predict['detail']
    assert 'error' in detail
    assert 'model_path' in detail
    assert 'load_error' in detail
    assert detail['error'] == 'Model not loaded'
    assert detail['model_path'] == '/nonexistent/model.pkl'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
