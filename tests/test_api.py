"""Run python -m unittest discover -s tests from the root."""
import unittest
from io import BytesIO
from PIL import Image
from fastapi.testclient import TestClient
from app import app

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(app); cls.client.__enter__()
    @classmethod
    def tearDownClass(cls): cls.client.__exit__(None,None,None)
    def test_health(self): self.assertEqual(self.client.get('/api/health').json()['status'],'ready')
    def test_prediction(self):
        buf=BytesIO();Image.new('RGB',(300,250),(120,160,40)).save(buf,'PNG')
        r=self.client.post('/api/predict',files={'file':('test.png',buf.getvalue(),'image/png')});self.assertEqual(r.status_code,200);data=r.json();self.assertEqual(len(data['models']),2)
        for result in data['models']:
            self.assertEqual(len(result['top5']),5);self.assertGreater(result['latency_ms'],0);self.assertTrue(0<=result['confidence']<=100)
            self.assertEqual(result['top5'][0]['label'],result['label'])
    def test_invalid(self): self.assertEqual(self.client.post('/api/predict',files={'file':('text.jpg',b'not an image','image/jpeg')}).status_code,400)
    def test_frontend(self): self.assertEqual(self.client.get('/').status_code,200)
    def test_benchmark(self): self.assertIn('status',self.client.get('/api/benchmark').json())
if __name__=='__main__':unittest.main()
