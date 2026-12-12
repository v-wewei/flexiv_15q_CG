# Flexiv Rizon 4s 双臂与 Pantheon HandQ15 模型

- `robot_model/dual_flexiv_pantheon.urdf` 是 ASPIRE 仿真使用的整机 URDF。它包含左右各一台 7 轴机械臂、左右 HandQ15、腕部转接件及相机外形。每只手有 15 个主动关节，另有末节跟动关节。
- `robot_model/dual_flexiv_handq15.xml` 是由 URDF 转换的 MuJoCo MJCF，包含腕部转接件的固定变换、视觉与碰撞几何，以及张手和拇指–食指捏合两个预览关键帧。
- 网格和 OBJ 的 MTL 材质文件保存在 `robot_model/` 下。移动模型时可整体移动该目录，以保留相对路径。

## 在 MuJoCo 查看

进入 `flexiv-handq15-model` 目录，在自己的 Python 环境运行以下命令。模型预览和抓取场景使用 MuJoCo 4.1.0 验证。

```bash
python -m pip install mujoco==4.1.0
python preview.py
```

按 **P** 在张手和拇指–食指捏合之间切换，鼠标可旋转视角。无图形界面时运行 `python preview.py --check` 检查文件和关节是否能加载。已有原生 MuJoCo Viewer 时，也可打开 `robot_model/dual_flexiv_handq15.xml` 查看关键帧。已有 ASPIRE 时，可在其项目目录运行 `scripts/preview_flexiv_handq15.sh --urdf <robot_model/dual_flexiv_pantheon.urdf 的绝对路径>` 加载模型。

## 双臂抓取毛巾

`robot_model/towel_scene.xml` 包含 100 × 100 cm 的桌面，桌面中心为世界坐标 `(0.85, 0, 0.72) m`。毛巾展开尺寸为 75 × 35 cm。`TowelEnv.reset(seed)` 将毛巾两端收拢，再沿不同方向折入侧边，形成松散且层叠不齐的布团。每个种子决定折痕位置、角度、投放朝向和落点。布团最低点从桌面上方 9–15 cm 处释放，在重力和自碰撞作用下落到桌面。落桌后按顶点位移检查布料是否静止，整个初始化最多推进 4 秒仿真时间。重置返回此时的布料顶点；部分松动的折层还会继续滑动。双臂停在掌心朝下的初始姿势，可从此状态运行自己的策略。

毛巾总质量为 131.25 g，弹性厚度为 1.5 mm，碰撞半径为 2 mm。默认网格为 9 × 17，添加 `--fine` 会将毛巾网格改为 15 × 31，间距为 2.5 cm。两种网格均使用 2 ms 步长、CG 求解器，以及 `robot_model/towel_cloth.xml` 中的布料材料和接触参数。

```bash
python towel_env.py --seed 0
python towel_env.py --seed 0 --check
python towel_env.py --seed 0 --fine
```

按 **G** 时，以世界 Z 坐标最高的毛巾顶点为抓取点，比较它到左右手 TCP 的三维距离，由较近的一只手捏取并提拉。第一只手到达目标后保持抓点，布料摆动减弱后，另一只手抓取此时 Z 坐标最低的顶点。以第一抓点为圆心、两抓点的距离为半径，第二只手沿朝向其一侧的圆弧运动，终点高度为世界 Z = 1.50 m。终点 X 和 Y 由圆弧与该高度平面的交点决定。圆弧完成后，第一只手松开毛巾并返回初始姿势，第二只手继续握住刚才的抓点，将它移到该手的提拉目标。默认用 MuJoCo 约束辅助保持捏取，`--contact-only` 可关闭辅助。

第二只手接近最低点时，会检查每段路径与机械臂、手和桌面的碰撞。若抓点在持巾手一侧，优先从外侧和下方接近。遇到碰撞时，第二只手沿原路退出并尝试其他绕行路径。

交接到达提拉目标后，持巾手保持抓取，沿世界 Z 轴上下抖动三次，帮助折层展开。轨迹以提拉目标为中心，默认振幅为 10 cm。程序会在关节限位或碰撞限制下尝试更小的振幅。抖动结束后，持巾手回到目标位置。

左手使用绿色目标球，默认世界坐标为 `(0.90, +0.10, 1.60) m`。右手使用蓝色目标球，默认世界坐标为 `(0.90, −0.10, 1.60) m`。抓取前按 **F8** 编辑左手目标，按 **F9** 编辑右手目标。下表中的按键每次移动目标 2 cm。

| 按键 | 世界坐标方向 |
|---|---|
| **6 / 7** | −X / +X |
| **8 / 9** | −Y / +Y |
| `-` / `=` | −Z / +Z |

按 **R** 重置当前种子，按 **N** 切换到下一团毛巾。两种重置均保留调整过的目标位置。也可通过 `--lift-target X Y Z` 给两只手指定相同的提拉目标，单位为米。`--check` 在无窗口模式下验证首次提拉、圆弧终点、交接终点和第一只手复位。如果程序无法规划交接，第一只手继续握住毛巾。

### 抓取初始姿势

初始姿势保存在场景的 `towel_ready` 关键帧。双臂关于机身中线（Y = 0）近似镜像，肘部自然下垂，两手掌心正对桌面（手掌局部 +X 轴指向世界 −Z），手指自然弯曲。左右手的工具中心点（TCP）取拇指和食指指端碰撞几何中心的中点，世界坐标分别约为 `(1.028, +0.368, 0.947) m` 和 `(1.030, −0.368, 0.949) m`，距桌面约 23 cm。触发抓取后，双手从该姿势平滑移动到对应毛巾位置的接近点。下表为 URDF 坐标系中的机械臂关节角度。MuJoCo 控制输入使用弧度。

| 手臂 | A1 | A2 | A3 | A4 | A5 | A6 | A7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 左 | 37.95° | 98.69° | 21.89° | 91.88° | 14.08° | 63.92° | −44.75° |
| 右 | −24.35° | −103.33° | 169.89° | 106.14° | −65.40° | 66.91° | 86.93° |

可在自己的控制脚本中导入 `TowelEnv`。`TowelEnv(fine=True)` 使用高分辨率网格。`reset(seed)` 返回静置后的毛巾顶点坐标。`step(targets, steps=1)` 按 `joint_names` 的顺序接收 44 个关节角目标，`ready_targets` 提供初始命令。`towel_vertices` 提供当前布料顶点的世界坐标。

## Newton Style3D 双臂毛巾仿真

`newton_towel_env.py` 使用 [cloth_sim 的 Newton 架构](https://github.com/kywind/cloth_sim/blob/d7bf60f/sim/env/cloth_env_base.py)。Newton 的 MuJoCo Warp 求解器推进 URDF 中的 Flexiv 双臂和 HandQ15，Style3D 求解器处理毛巾的拉伸、弯曲和自碰撞。每个子步计算布料与手和桌面的接触，并将接触反力传回刚体求解器。逆运动学与路径避碰使用独立的刚体模型。

在具备 CUDA 的 Linux 环境中，使用 `uv` 安装并启动。安装脚本会在 `.venv-newton` 中安装参考项目使用的 Newton 提交。首次启动需要编译 GPU 内核。

```bash
./setup_newton.sh
.venv-newton/bin/python -E newton_towel_env.py --seed 0
.venv-newton/bin/python -E newton_towel_env.py --seed 0 --check
```

Newton 默认使用 15 × 31 网格，`--coarse` 可切换到 9 × 17 网格。按 **G** 从最高点提起毛巾，随后让另一只手抓住最低点、沿圆弧抬升、接手并抖动。按 **R** 重置，**N** 切换种子，**F8 / F9** 选择提拉目标，**Esc** 退出。默认通过腕部附加的约束辅助保持抓点，`--contact-only` 只使用接触。无窗口模式 `--check` 会验证提拉、圆弧和交接误差。场景布局和控制目标沿用上面的双臂毛巾任务。

### 使用 cuMotion 规划机械臂路径

在支持 NVIDIA GPU 的 Docker 环境中运行以下命令。安装脚本使用 [NVIDIA cuMotion 2.0.0](https://github.com/nvidia-isaac/cumotion/releases/tag/v2.0.0) 的 CUDA 13.2 版本，在 Ubuntu 24.04 容器内运行规划器。Newton 和查看器在主机上运行。

```bash
./setup_cumotion.sh
.venv-newton/bin/python -E newton_towel_env.py --planner cumotion --seed 0
.venv-newton/bin/python -E newton_towel_env.py --planner cumotion --seed 0 --check
```

cuMotion 对单臂的 7 个关节规划接近、提拉和撤回路径。桌子、底座和另一只手臂参与避碰，另一只手臂的碰撞球根据当前姿势更新。程序会按完整的机器人碰撞网格复核返回的路径，包括手指。毛巾的接触由 Newton 处理，捏取、圆弧、交接和抖动仍沿用任务的专用轨迹。

## 可选的 Genesis IPC 仿真

`genesis_towel_env.py` 参考 [Genesis 的 IPC 机器人与布料示例](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/ipc/ipc_robot_cloth_teleop.py)。Genesis 刚体求解器推进双臂和手，IPC 处理毛巾自碰撞、毛巾与桌面及手指的接触。手指第 2–4 节使用双向软约束耦合。刚体间碰撞由 Genesis 刚体求解器处理，以免相邻手指外壳的重叠导致 IPC 初始化失败。Genesis 原生查看器显示机器人、毛巾和可移动的目标球。独立的 Genesis 刚体场景用于逆运动学与避碰检测，规划过程不会改变正在运行的 IPC 场景。

机器人通过 Genesis 的原生 URDF 解析器加载 `robot_model/dual_flexiv_pantheon.urdf`，关节姿势来自 `robot_model/towel_poses.json`。任务策略和交互命令在 `towel_task.py` 中。Genesis 入口不读取 MJCF，不调用 MuJoCo 的仿真、运动学或查看器接口。[Genesis 1.5.0 本身依赖 MuJoCo](https://github.com/Genesis-Embodied-AI/genesis-world/blob/v1.5.0/pyproject.toml)，安装时 pip 会自动处理该依赖。

在 Linux x86-64、Python 3.13 和可用的 NVIDIA GPU 上运行以下命令。即使 Genesis 使用 CPU 后端或指定 `--check`，其 [IPC 后端仍需要 NVIDIA GPU](https://github.com/Genesis-Embodied-AI/genesis-world#optional-extras)。安装脚本创建独立的 `.venv-genesis`，保留原有的 `.venv`。

```bash
./setup_genesis.sh
.venv-genesis/bin/python -E genesis_towel_env.py --seed 0 --check
.venv-genesis/bin/python -E genesis_towel_env.py --seed 0
.venv-genesis/bin/python -E genesis_towel_env.py --seed 0 --fine
```

按 **G** 执行同一套抓取策略，按 **Esc** 退出 Genesis 查看器。**R**、**N**、**F8**、**F9** 和目标移动按键保持不变。`--fine` 只更换毛巾网格。两种模拟器共用初始姿势、目标、最高点和最低点选择、避碰、圆弧运动、交接与抖动逻辑。

IPC 从平铺网格建立毛巾的静止形状，在 0.6 秒内用临时约束将各顶点向相同种子生成的布团位置收拢，然后解除约束，让毛巾落桌。这样可以在收拢过程中检测自碰撞。两种求解器下同一随机种子的落桌形状和实际抓取点可能不同。IPC 的厚度参数为单侧半径 0.75 mm，对应 1.5 mm 总厚度。默认抓取使用 [libuipc 的顶点软约束](https://spirimirror.github.io/libuipc-doc/tutorial/animation/) 跟随手腕，`--contact-only` 关闭抓取辅助。该功能和原生 URDF 加载用到 Genesis 内部接口，版本固定在 `requirements-genesis.txt` 中。

无需 GPU 即可运行 `.venv-genesis/bin/python -E -m unittest -v test_genesis_towel`，检查 Genesis 原生机器人姿势、提拉目标的逆解与碰撞、两种毛巾网格和抓点约束的切换。完整的 Genesis 物理仿真需在上述环境中运行 `--check`。

## 关键帧

角度以源 URDF 坐标的度数表示。双臂的关键帧 A1–A7 分别为：

| 左臂 | 右臂 |
|---|---|
| −10, +90, +10, +90, 0, +80, −90 | +10, −90, +10, −90, +160, +80, +110 |

捏合的左拇指为 −5.6, 50, 7，左食指为 0.4, 55, 22.9，右拇指为 17.5, 55, 7，右食指为 0.1, 55, 22.9。中指、无名指和小指沿用张手姿势。

## 来源

原始模型来自 `steleop-pre-agentic/assets/dualarm_flexiv_pantheon/`，该资产目录最近一次提交为 `d059ee7`。导入 MuJoCo 4.1.0 时移除了 `link4.obj`、`link6.obj` 和 `link7.obj` 末尾不完整的面记录。上游仓库尚未提供统一的顶层许可证。公开发布前请核实各资产的许可范围。
