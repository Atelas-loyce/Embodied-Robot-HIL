import struct
import binascii

# 通信协议常量
HEADER = b"\xA5\x5A"

TYPE_COMMAND = 0x01
TYPE_STATUS = 0x02

COMMAND_FRAME_SIZE = 15
STATUS_FRAME_SIZE = 12


# 1. CRC16 校验
def crc16(data):
    return binascii.crc_hqx(data, 0xFFFF)


# 2. 构建控制指令帧
def build_command(seq, target_left, target_right,
                  feedback_left, feedback_right):

    body = struct.pack(
        "<BBBhhhh",
        seq,
        TYPE_COMMAND,
        8,
        target_left,
        target_right,
        feedback_left,
        feedback_right
    )

    crc = crc16(body)

    frame = HEADER + body + struct.pack("<H", crc)

    return frame


# 3. 状态帧解析器
class StatusParser:

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):

        self.buffer.extend(data)

        results = []

        while True:

            # 寻找帧头
            index = self.buffer.find(HEADER)

            if index == -1:

                if self.buffer.endswith(b"\xA5"):
                    self.buffer[:] = b"\xA5"
                else:
                    self.buffer.clear()

                break

            # 删除帧头之前的无效数据
            del self.buffer[:index]

            # 判断类型和长度
            if len(self.buffer) < 5:
                break

            if (self.buffer[3] != TYPE_STATUS
                    or self.buffer[4] != 5):

                del self.buffer[0]
                continue

            # 等待完整的数据帧
            if len(self.buffer) < STATUS_FRAME_SIZE:
                break

            frame = bytes(self.buffer[:STATUS_FRAME_SIZE])

            # CRC校验
            received_crc = struct.unpack("<H", frame[10:12])[0]

            calculated_crc = crc16(frame[2:10])

            if received_crc != calculated_crc:

                del self.buffer[0]
                continue

            # 提取序号
            seq = frame[2]

            # 解码左右轮PWM和有效标志
            pwm_left, pwm_right, active = struct.unpack(
                "<hhB", frame[5:10]
            )

            # 删除已经解析的数据帧
            del self.buffer[:STATUS_FRAME_SIZE]

            # 检查控制参数
            if not (-1000 <= pwm_left <= 1000
                    and -1000 <= pwm_right <= 1000
                    and active in (0, 1)):
                continue

            # 保存解析结果
            results.append(
                (seq, pwm_left, pwm_right, active)
            )

        return results