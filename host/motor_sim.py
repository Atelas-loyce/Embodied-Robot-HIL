class MotorModel:

    def __init__(self):
        self.speed = 0.0
        self.K = 400.0
        self.tau = 0.2
        self.dt = 0.02

    def update(self, pwm):

        # 1. PWM 输入限幅
        pwm = max(-1000, min(1000, pwm))

        # 2. PWM 归一化
        u = pwm / 1000.0

        # 3. 计算电机转速变化率
        acceleration = (self.K * u - self.speed) / self.tau

        # 4. 更新电机实际速度
        self.speed += acceleration * self.dt

        # 5. 返回更新后的速度
        return self.speed