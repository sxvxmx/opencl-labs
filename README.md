# OpenCL: параллельные вычисления

Примеры вычислений на GPU с OpenCL и сравнение с реализациями на CPU с OpenMP.

- `super-boring-task` — операции линейной алгебры.
- `reduce-scan` — редукция и префиксное суммирование.
- `filter` — фильтрация и упаковка элементов.
- `ray-tracing` — трассировка лучей.
- `sph` — моделирование жидкости методом сглаженных частиц.

## Сборка

Нужны C++-компилятор с поддержкой OpenMP, заголовки и библиотека OpenCL, а также драйвер GPU. Для трассировки дополнительно нужны Theora и `pkg-config`, для SPH — также OpenGL, GLU, GLEW и GLUT. Makefile используют `g++` и флаг `-fopenmp`.

```sh
make -C reduce-scan
./reduce-scan/build/reduce-scan
```

Другие примеры собираются аналогично: `make -C filter`, `make -C super-boring-task`, `make -C ray-tracing` и `make -C sph`.

## Результаты

Изображения ниже получены из [отчёта](opencl-report.pdf), где приведены замеры на NVIDIA A100 и сравнение с OpenMP.

**Трассировка лучей, OpenCL**

![Результат трассировки лучей](docs/images/ray-tracing.png)

**SPH, OpenCL — 1024 частицы после 90 кадров**

![Моделирование жидкости методом SPH](docs/images/sph.png)
