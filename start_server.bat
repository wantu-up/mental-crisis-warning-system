@echo off
REM ==========================================
REM 心理危机智能陪伴助手 - Windows 一键启动脚本
REM ==========================================
REM 流程:
REM   1. 检查 Python 环境
REM   2. 安装依赖 (pip install -r requirements.txt)
REM   3. 初始化数据库 (python fix_db.py)
REM   4. 生成训练数据 (python gen_data.py)
REM   5. 训练 KNN 模型 (python train_knn.py)
REM   6. 启动服务 (python main.py)
REM   7. 打开浏览器 http://localhost:8000
REM ==========================================

chcp 65001 >nul
title 心理危机智能陪伴助手 - 启动脚本
cd /d "%~dp0"

echo ============================================================
echo            心理危机智能陪伴助手 - 一键启动
echo ============================================================
echo.

REM ---------- 步骤 1: 检查 Python 环境 ----------
echo [1/6] 检查 Python 环境...
where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python, 请先安装 Python 3.8+ 并加入 PATH。
    echo        下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)
python --version
if errorlevel 1 (
    echo [错误] Python 不可用, 请检查安装。
    pause
    exit /b 1
)
echo [完成] Python 环境检查通过。
echo.

REM ---------- 步骤 2: 安装依赖 ----------
echo [2/6] 安装依赖 (pip install -r requirements.txt)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [警告] 部分依赖安装失败, 将继续尝试启动。
    echo        (完整功能需安装 langchain / chromadb / sentence-transformers 等)
    echo        若仅使用基础功能, 可忽略此警告。
) else (
    echo [完成] 依赖安装完成。
)
echo.

REM ---------- 步骤 3: 初始化数据库 ----------
echo [3/6] 初始化数据库 (python fix_db.py)...
python fix_db.py
if errorlevel 1 (
    echo [错误] 数据库初始化失败。
    pause
    exit /b 1
)
echo [完成] 数据库初始化完成。
echo.

REM ---------- 步骤 4: 生成训练数据 ----------
echo [4/6] 生成心理测评训练数据 (python gen_data.py)...
python gen_data.py
if errorlevel 1 (
    echo [错误] 训练数据生成失败。
    pause
    exit /b 1
)
echo [完成] 训练数据生成完成。
echo.

REM ---------- 步骤 5: 训练 KNN 模型 ----------
echo [5/6] 训练 KNN 风险评估模型 (python train_knn.py)...
python train_knn.py
if errorlevel 1 (
    echo [错误] 模型训练失败。
    pause
    exit /b 1
)
echo [完成] KNN 模型训练完成, 已保存 knn_model.pkl。
echo.

REM ---------- 步骤 6: 启动服务 ----------
echo [6/6] 启动服务 (python main.py)...
echo      服务地址: http://localhost:8000
echo      健康检查: http://localhost:8000/api/health
echo      (服务将在新窗口启动, 关闭该窗口即可停止服务)
echo.

REM 在新窗口启动服务, 避免阻塞当前脚本
start "心理危机智能陪伴助手 - 服务端" python main.py

REM 等待服务启动 (给 uvicorn 几秒钟初始化)
echo 等待服务启动...
timeout /t 5 /nobreak >nul

REM ---------- 打开浏览器 ----------
echo 打开浏览器 http://localhost:8000 ...
start http://localhost:8000

echo.
echo ============================================================
echo  启动完成!
echo  - 服务已在新窗口运行: http://localhost:8000
echo  - 关闭服务: 关闭弹出的 "服务端" 命令行窗口
echo  - 重新初始化: 再次运行本脚本即可
echo ============================================================
echo.
pause
