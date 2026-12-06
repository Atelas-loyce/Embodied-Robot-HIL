import serial
import time

from motor_sim import MotorModel
from hil_protocol import build_command, StatusParser


# 1. 创建两个独立的电机模型
left_motor = MotorModel()
right_motor = MotorModel()

parser = StatusParser()


# 2. 设置左右轮目标速度
target_left = 100
target_right = 200

feedback_left = 0
feedback_right = 0

seq = 0


# 3. 初始化串口
ser = serial.Serial(
    port="COM4",
    baudrate=115200,
    bytesize=8,
    parity="N",
    stopbits=1,
    timeout=0.02
)


print("双轮硬件在环仿真实验启动")

try:

    ser.reset_input_buffer()

    # 4. 发送第一条控制指令
    frame = build_command(
        seq,
        target_left,
        target_right,
        feedback_left,
        feedback_right
    )

    ser.write(frame)

    last_status_time = time.monotonic()

    # 5. 进入闭环控制
    while True:

        data = ser.read(ser.in_waiting or 1)

        results = parser.feed(data)

        if results:

            # 获取最新的控制结果
            rx_seq, pwm_left, pwm_right, active = results[-1]

            last_status_time = time.monotonic()

            # 判断STM32控制状态
            if active == 0:
                pwm_left = 0
                pwm_right = 0

            # 6. 更新两个电机模型
            speed_left = left_motor.update(pwm_left)
            speed_right = right_motor.update(pwm_right)

            feedback_left = round(speed_left)
            feedback_right = round(speed_right)

            # 7. 更新数据帧序号
            seq = (seq + 1) % 256

            # 8. 构建新的控制指令
            frame = build_command(
                seq,
                target_left,
                target_right,
                feedback_left,
                feedback_right
            )

            # 9. 发送给STM32
            ser.write(frame)

            # 10. 打印运行状态
            print(
                f"SEQ:{rx_seq:3d} | "
                f"L:{speed_left:7.2f}/{target_left} | "
                f"R:{speed_right:7.2f}/{target_right} | "
                f"PWM_L:{pwm_left:4d} | "
                f"PWM_R:{pwm_right:4d} | "
                f"Active:{active}"
            )

        # 上位机通信超时检查
        if time.monotonic() - last_status_time > 0.3:

            print("接收STM32状态帧超时")

            break

except KeyboardInterrupt:

    print("实验结束")

finally:

    ser.close()

    print("串口已关闭")