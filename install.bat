@echo off
echo ========================================
echo  AccidentWatch Pro — Install Script
echo ========================================
echo.
echo [1/3] Installing PyTorch with CUDA GPU support...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
echo.
echo [2/3] Installing YOLOv8...
pip install ultralytics==8.3.0
echo.
echo [3/3] Installing remaining packages...
pip install flask==3.0.0 flask-socketio==5.3.6 python-dotenv==1.0.0 simple-websocket==1.1.0 opencv-python==4.9.0.80 numpy==1.26.4 Pillow==10.2.0 scipy==1.12.0 deep-sort-realtime==1.3.2 requests==2.31.0 twilio==8.10.0
echo.
echo [CHECK] Verifying GPU...
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
echo.
echo ========================================
echo  Done! Edit .env then run: python app.py
echo ========================================
pause
