# ArmPi Ultra 实时视觉抓取

基于 ROS 2 Humble、Aurora 930 RGB 相机和 Hiwonder ArmPi Ultra 的蓝色物块视觉抓取项目。程序在树莓派 `ArmPiUltra` 容器里运行，提供终端按键控制和浏览器实时监控界面。

> 本项目直接控制真实舵机。机械臂运动范围内不要放人、手或其他设备；第一次运行或修改几何参数后，先空载低速验证，再放置蓝块。软件取消不是硬件急停，紧急情况直接断开驱动板电源。

## 功能概览

- 默认相机域持续读取 Aurora 930 RGB；默认约 12 fps。
- HSV 高饱和蓝色分割、亮度顶面提取、已知 40 mm 边长 PnP 定位。
- 标准状态机：
  ```text
  OBSERVE → SEARCH → LOCATE → PREGRASP → ALIGN → ROTATE_WRIST
          → DESCEND → CLOSE → VERIFY_GRIP → LIFT → SUCCESS
  ```
- 找不到蓝块时，底座 `ID6` 前半球扫视，腕俯仰 `ID3` 缓慢抬起扩大视野；确认候选后自动恢复抓取。
- 近处保持 85° 垂直顶抓；中、远距离使用斜向或低角度接近，并在抓取前查询 IK 预检。
- 顶抓对准采用蓝块面积质心二维闭环，腕滚 `ID2` 使爪口与蓝块一组对边平行。
- 夹爪位置确认夹持：夹住约 438，空夹约 570；抬升后再次回读确认未松脱。
- 终端按键 `H / Space / S / Q`。
- 浏览器监控：实时叠加外接矩形、质心、顶面四点、抓取设定点，并显示当前阶段、测量值、最近状态和操作按钮。
- 支持 `--simulate` 无硬件闭环测试；该模式不访问 ROS、相机或舵机。

## 目录

```text
ArmPi-Ultra-Vision-Grasp/
├── keyboard_grasp.py        # 推荐入口：键盘 + 网页控制 + 状态日志
├── dashboard.py             # HTTP 界面、只读预览流、共享原始帧
├── grasp_dashboard.html     # 无外部依赖的监控页面
├── realtime_grasp.py        # ROS驱动、相机流、状态机执行、动作原语
├── grasp_fsm.py             # 与硬件无关的状态机、数据结构和握持分类
├── realtime_vision.py       # 蓝块定位、PnP、质心/角度测量、画面标注
├── requirements.txt
└── tests/
    ├── fixtures/            # 三组精简视觉回归实拍帧
    ├── test_grasp_fsm.py
    ├── test_realtime_vision.py
    └── test_runtime_integration.py
```

## 运行环境

当前实机环境：

- 树莓派 Linux + Docker 容器 `ArmPiUltra`，容器用户 `ubuntu`。
- 容器工作目录 `/home/ubuntu/arm_grasp`。
- ROS 2 Humble，控制域：
  ```bash
  export ROS_DOMAIN_ID=71
  export ROS_LOCALHOST_ONLY=1
  ```
- 相机原始驱动在默认域，发布：
  ```text
  /depth_cam/rgb/image_raw
  /depth_cam/rgb/camera_info
  ```
- Python 3.10+、`numpy`、`opencv-python-headless`。
- ROS 依赖由原厂镜像提供：`kinematics`、`servo_controller`、`ros_robot_controller` 等消息/服务。

`requirements.txt` 仅列纯 Python 依赖。不要在已由原厂镜像配置好的 ROS 环境中随意 `pip install --upgrade` ROS 相关包。

## 部署到树莓派

Windows PowerShell 示例（将 `raspberrypi` 换成实际 SSH 地址）：

```powershell
scp .\keyboard_grasp.py .\dashboard.py .\grasp_dashboard.html .\realtime_grasp.py .\realtime_vision.py .\grasp_fsm.py .\requirements.txt raspberrypi:/home/pi/arm_grasp_deploy/
```

登录树莓派后复制到容器：

```bash
ssh raspberrypi
docker cp /home/pi/arm_grasp_deploy/. ArmPiUltra:/home/ubuntu/arm_grasp/
```

容器里的 `dashboard.py` 与 `grasp_dashboard.html` 必须位于同一目录。

## 启动前检查

在树莓派终端确认供电、控制串口和设备：

```bash
vcgencmd get_throttled
ls -l /dev/rrc
docker inspect -f '{{.State.Status}}' ArmPiUltra
```

确认控制域节点：

```bash
docker exec -u ubuntu -w /home/ubuntu ArmPiUltra bash -lc \
'source ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=71 ROS_LOCALHOST_ONLY=1; ros2 node list'
```

应看到：

```text
/controller_manager
/kinematics
/ros_robot_controller
/servo_manager
```

同时确认 `/servo_controller` 有订阅者：

```bash
docker exec -u ubuntu -w /home/ubuntu ArmPiUltra bash -lc \
'source ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=71 ROS_LOCALHOST_ONLY=1; ros2 topic info /servo_controller -v'
```

`controller_manager` 应显示为订阅者。舵机使能前确保机械臂周围清空；如果之前关闭过力矩，需先在原厂工具或驱动中重新使能，再运行本项目。

## 推荐运行方式：键盘 + 网页

```bash
docker exec -it -u ubuntu -w /home/ubuntu/arm_grasp ArmPiUltra bash -lc \
'source /home/ubuntu/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=71 ROS_LOCALHOST_ONLY=1; python3 -B keyboard_grasp.py'
```

启动成功会显示监控地址：

```text
ArmPi Ultra 视觉抓取键盘控制
  H = 取消并回 home    Space = 抓取一次    S = 取消并松开夹爪    Q = 退出
  实时监控界面: http://127.0.0.1:8080 ...
```

### 按键

| 按键 | 动作 |
|---|---|
| `H` | 取消当前自动循环，回观察位并自动居中观察蓝块；也会松开夹爪 |
| `Space` | 从观察位开始一次自动抓取；成功后再次按空格会提示先松爪复位蓝块 |
| `S` | 取消当前循环并松开夹爪 |
| `Q` | 退出键盘和网页服务 |

只运行一个 `keyboard_grasp.py`。`H`、`S` 是软件级任务取消：如果相机子进程或一次舵机动作正在完成，需要短暂等待。紧急情况直接断电。

### 浏览器监控

- 树莓派本机/VNC 桌面：`http://127.0.0.1:8080`
- 同一热点/局域网的电脑：`http://<树莓派IP>:8080`，例如 `http://192.168.137.68:8080`

界面中：

- 绿色框：检测到蓝块且 PnP 位姿有效；
- 橙色框：看到蓝块但位姿暂不在可抓取范围；
- 红色圆点+白十字：蓝色轮廓面积质心；
- 黄色四边形：顶面 PnP 四点；
- 黄色十字：顶抓固定像素设定点 `(365.0, 340.5)`；
- 侧栏：当前阶段、中文状态细节、质心、外接框、轮廓面积、PnP RMS、预览 fps、最近状态；
- 按钮“回 HOME / 执行抓取 / 松开夹爪”：进入同一控制器的命令队列，与键盘按键等价。

监控预览是只读的，不直接驱动舵机。控制与界面共用持续视频流；只有序号更新的原始帧才进入控制测量。预览流临时失败时抓取回退到独立取帧，速度会变慢。若端口被占用：

```bash
python3 -B keyboard_grasp.py --port 8081
```

或确认旧键盘进程已退出后重启。不要为了绕过端口占用而同时运行两个控制进程。

## 可选：无界面直接实机入口

```bash
docker exec -it -u ubuntu -w /home/ubuntu/arm_grasp ArmPiUltra bash -lc \
'source /home/ubuntu/ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=71 ROS_LOCALHOST_ONLY=1; python3 -B realtime_grasp.py --execute --cycles 1 --max-attempts 2 --log /tmp/grasp-run.jsonl'
```

该入口不包含键盘取消；用于独立调试和记录 JSONL。`--execute` 才允许真实运动。

## 无硬件仿真

```bash
python -B realtime_grasp.py --simulate --cycles 2 --max-attempts 2 --log /tmp/sim.jsonl
python -B realtime_grasp.py --simulate-empty-first --cycles 1 --max-attempts 2
```

仿真驱动不访问相机、ROS 或舵机，仅验证状态机、空夹重试、日志等软件链路，不代表实机抓取精度。

## 状态、视觉和夹持判定

### 观察与扫视

- 蓝块完整且连续两帧有效、外接框各坐标变化不超过 12 px 才认为稳定。
- 初始观察失败后进入 `SEARCH`。
- 扫视时底座 `ID6` 每次约 45 脉冲向正方向转到 920，同时 `ID3` 每次减 5 脉冲缓慢抬腕；然后反向扫到 90。
- 扫视候选至少两张相近有效帧才确认；确认后直接作为观察结果进入定位，不重复等待。
- 全范围找不到时回 home 并失败。

### 抓取姿态规划

目标顶面中心由 PnP 转到基座坐标，按水平半径选择首选方案：

| 水平半径 | 首选 | 预抓取/终点几何 |
|---:|---|---|
| ≤220 mm | `top`, 85° | 顶面上方10 mm；沿世界 z 降66 mm |
| 220–300 mm | `oblique`, 60° | 预抓取点=终点−斜轴×90 mm；沿斜轴走90 mm；终点约顶面下106 mm；之后纯竖直再降100 mm |
| >300 mm | `low_angle`, 30° | 预抓取点=终点−斜轴×110 mm；沿斜轴走110 mm；终点约顶面下56 mm；之后纯竖直再降100 mm |

发送运动前，`plan_and_check_grasp()` 对预抓取、路径中间点、斜向终点和最终下探点调用 IK，检查解存在且关节脉冲在软范围 60–940。首选不可行时自动尝试更小俯仰角，全部失败则报告 `no_feasible_grasp_candidate`，不下降。

**这些几何量是实机调试过程中的经验参数，不是完整碰撞建模。** 远距离分支目前不做顶抓专用的固定像素伺服与 `ID2` 对边旋转，仍需人工确认 IK 轨迹和桌面间隙。

### 顶抓二维对准

- 目标设定点来自成功实拍帧标定：蓝块面积质心 `(365.0, 340.5)` px。
- 左右 `error_x=质心x−365`，上下 `error_y=质心y−340.5`。
- 两轴同时超差时先修相对更严重的一轴。
- 底座步长按误差分段：>160 px 最多72脉冲，80–160 px 最多48，≤80 px 最多24；增益0.30 pulse/px，非零最小5脉冲；目标裁剪到65–935。
- 上下按约3.4 px/mm换算，最多3 mm，只动肩、肘、腕，不动底座。
- 底座与上下自由空间修正使用四段 smoothstep 轨迹，减少急起急停。
- 连续3张新帧、跨度≥0.20 s、左右误差≤8 px、上下≤12 px后允许下降；修正、丢帧或超差都会清零计时。

### 腕滚对边

顶抓首次抓取成功后，PnP 蓝块局部 x 轴投影到图像平面。正方形每90°对称，取最近一组对边；`ID2` 约 `0.24°/脉冲`，基准确认 `503` 约对应 `+1.35°`。`align_wrist()` 用四段 S 曲线，旋转约0.2–0.4 s完成。角度来自离线标定，旋转蓝块后需现场确认方向与最终爪口。

### 夹持确认

来自实机证据的夹爪读数：

```text
张开约200～203
空夹约570～571
夹住40 mm蓝块约438（一次实际自动日志为445）
```

状态机将约380–546判为夹住，≥562判为空夹，中间值或缺失判为不确定。闭合后先读一次，抬起后再读一次，松开即重试。

## 参数速查

| 位置 | 参数 | 当前默认 |
|---|---|---:|
| `FSMSettings` | 观察稳定次数 / 观察尝试 | 2 / 5 |
| `FSMSettings` | 对准容差 x / y | 8 / 12 px |
| `FSMSettings` | 下降前连续新帧 / 保持时间 | 3 / 0.20 s |
| `FSMSettings` | 默认抓取尝试次数 | 3（键盘入口设为2） |
| `LiveGraspDriver` | 张开 / 闭合 | 200 / 570脉冲 |
| `LiveGraspDriver` | 顶抓下降 / 抬升 | 66 / 11 mm |
| `LiveGraspDriver` | 非顶抓额外纯竖直下探 | 100 mm |
| `LiveGraspDriver` | 对准最小采样间隔 | 100 ms |
| `choose_approach_plan` | 顶抓阈值 / 斜抓阈值 | 220 / 300 mm |
| `choose_approach_plan` | 斜抓后撤行程 / 终点下沉 | 90 mm / 106 mm |
| `choose_approach_plan` | 低角度后撤行程 / 终点下沉 | 110 mm / 56 mm |

修改参数后先在无蓝块或空载状态验证，再实机抓取。

## 日志

- 键盘入口每次结果追加到容器 `/tmp/keyboard-grasp.jsonl`。
- 直接入口写到 `--log` 指定路径。
- 最近对准图 `/tmp/grasp-align-last.jpg`，最近观察图 `/tmp/grasp-observe-last.jpg`。
- 查看最新键盘日志的简要轨迹可在树莓派执行：

```bash
docker exec -u ubuntu ArmPiUltra python3 -c \
"import json; rows=[json.loads(l) for l in open('/tmp/keyboard-grasp.jsonl') if l.strip()]; r=next(x['result'] for x in reversed(rows) if x.get('event')=='grasp_result'); print(r['phase'],r['reason']); [print(e['phase'],e['event'],e['details']) for e in r['trace'] if e['event'] in ('pregrasp','center_correction','wrist_align','descend','grip_check','failed')]"
```

## 运行测试

在项目根目录：

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

发布精简后保留 24 项测试：

- 状态机、夹持分类、腕滚角度、接近规划和空夹重试；
- 四张实拍夹具图的 PnP 与质心回归；
- CLI 仿真两轮、首轮夹空重试、未授权运动拒绝。

这里的“通过”仅代表软件测试通过；真实机械臂轨迹、碰撞和夹持需要实机验收。

## 常见问题

### 六路位置全部 `null`

多为底层节点失效或重复占用 `/dev/rrc`。容器里同时存在带 `--ros-args` 和不带参数的多个 `ros_robot_controller` 会触发：

```text
SerialException: device reports readiness to read but returned no data
(device disconnected or multiple access on port?)
```

先停止全部底层进程，确认一个都没有，再只启动一份：

```bash
docker exec -u ubuntu ArmPiUltra bash -lc \
'pkill -TERM -f "^/usr/bin/python3 /home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller" || true'
sleep 2
docker exec -u ubuntu ArmPiUltra bash -lc \
'pgrep -af "^/usr/bin/python3 /home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller" || echo NO_BOTTOM_PROCESS'
```

看到 `NO_BOTTOM_PROCESS` 后：

```bash
docker exec -d -u ubuntu -w /home/ubuntu ArmPiUltra bash -lc \
'source ros2_ws/install/setup.bash; export ROS_DOMAIN_ID=71 ROS_LOCALHOST_ONLY=1; exec /home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller > /tmp/ros_robot_controller_single.log 2>&1'
sleep 4
docker exec -u ubuntu ArmPiUltra tail -20 /tmp/ros_robot_controller_single.log
```

本项目运行时只读位置，不读取温度，规避原厂 SDK 温度解析曾出现的 `struct.error`。仍应立即处理串口断开和控制板供电问题，不能把全 `null` 当作视觉问题。

### 相机 `rc=2` / 没有 RGB 帧

确认驱动板和 Aurora 930 已上电、USB 已枚举；控制域节点和默认域相机节点是分开的。只重启相机 launch，不要运行会清理全部 ROS 的总启动脚本：

```bash
docker exec -d -u ubuntu -w /home/ubuntu ArmPiUltra bash -lc \
'source /home/ubuntu/ros2_ws/install/setup.bash; unset ROS_DOMAIN_ID ROS_LOCALHOST_ONLY; exec ros2 launch /home/ubuntu/ros2_ws/src/peripherals/launch/include/aurora930.launch.py > /tmp/aurora930_restart.log 2>&1'
sleep 6
docker exec -u ubuntu ArmPiUltra tail -25 /tmp/aurora930_restart.log
```

### 监控端口被占用

先正常按 `Q` 退出，再检查并结束旧 `keyboard_grasp.py`；不要同时开启多个控制器。若仅端口被其他程序占用可换 `--port 8081`。

### 舵机不动但节点都在

先看键盘 `H` 返回的 `readback_ok`。若为 `False`，处理串口/重复进程；若回读正常但无力矩，需重新使能舵机。若回读正常且有力矩但只有某模式不动，查看日志中 `approach_mode/pitch_deg/IK precheck/descend`。

### 抓取偏高或夹空

检查最新日志的 `target.top_center_base_m`、`pregrasp.radial_m/pitch_deg/pose_mm`、`descend.target_m/vertical_extra_m`、`grip_check.position`。远距离经验下降量可能因蓝块距离、PnP位置误差和桌面情况需要微调，不能仅凭程序返回 `success` 认定物理抓取成功。

## 已验证范围与限制

- 状态机、空夹重试、夹持阈值、规划函数和视觉像素回归由自动测试覆盖。
- 实机完成过视觉引导抓取，并记录过夹住时夹爪读数约438～445；这不等价于当前所有参数下多次稳定重复。
- 远程低角度/斜向抓取、100 mm额外竖直下探、动态 IK 候选回退和最新平滑轨迹仍需实机逐项确认。
- 当前没有完整夹爪三维碰撞模型、桌面平面实时障碍检测或自动 TCP 在线辨识。
- 电机温度不参与控制；温度读数接口曾被禁用。连续运行后应人工关注舵机、驱动板温度与供电，不依据本程序判断热安全。
- 本项目为实验性控制代码，不替代硬件限位、急停、供电保护或现场安全监督。

## 资料与安全

- 不要在源码、提交或聊天中写入 Wi-Fi、SSH、ROS 或 GitHub 密码/令牌。
- 仓库只包含运行代码、使用说明和四张测试夹具图，不包含固件、系统镜像、私有密钥或账号凭据。
- 实机部署前根据实际网络更新 SSH 地址；不要依赖历史 DHCP 地址。
