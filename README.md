# EdgeVision-Infer

C++17 端侧视觉异步推理部署引擎（YOLOv8n · ONNX Runtime / TensorRT INT8 · 对齐内存池 · AVX2 预处理优化）。

## 构建与测试

```bash
# 常规构建
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 开启 ASan + UBSan 调试构建（D2 并发与内存池验证必备）
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

## 工程目录

- `include/edgevision/`：公共头文件与数据结构
- `src/`：核心组件（内存池、线程池、有界队列、推理后端、前后处理）
- `tests/`：单元测试（CTest / GTest）
- `scripts/`：模型导出、图清理与校准脚本
- `experiments/`：量化对比与消融实验（如 `qat_demo.py`）
