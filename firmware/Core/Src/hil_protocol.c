/*
 * hil_protocol.c
 *
 *  Created on: 2026年11月25日
 *      Author: Loyce Karina
 */

#include "hil_protocol.h"
#include <string.h>

// 接收缓冲区
static uint8_t rx_frame[HIL_COMMAND_FRAME_SIZE];

static uint8_t rx_index = 0;


// 1. CRC16 校验函数

uint16_t HIL_CRC16(const uint8_t *data,
                   uint16_t length)
{
    uint16_t crc = 0xFFFF;

    for (uint16_t i = 0; i < length; i++)
    {
        crc ^= (uint16_t)data[i] << 8;

        for (uint8_t bit = 0; bit < 8; bit++)
        {
            if (crc & 0x8000)
            {
                crc = (crc << 1) ^ 0x1021;
            }
            else
            {
                crc <<= 1;
            }
        }
    }

    return crc;
}


// 2. 读取小端格式的16位有符号整数

static int16_t ReadInt16(const uint8_t *data)
{
    uint16_t raw = (uint16_t)data[0] |
                   ((uint16_t)data[1] << 8);

    if (raw >= 0x8000)
    {
        return (int16_t)((int32_t)raw - 65536);
    }

    return (int16_t)raw;
}


// 3. 将16位整数写入数据帧

static void WriteInt16(uint8_t *data,
                       int16_t value)
{
    uint16_t raw = (uint16_t)value;

    data[0] = (uint8_t)(raw & 0xFF);
    data[1] = (uint8_t)(raw >> 8);
}


// 4. 逐字节接收与解析

bool HIL_ParseByte(uint8_t byte,
                   HIL_Command *command)
{
    // 寻找第一个帧头
    if (rx_index == 0 && byte != HIL_HEAD_1)
    {
        return false;
    }

    // 检查第二个帧头
    if (rx_index == 1 && byte != HIL_HEAD_2)
    {
        rx_index = (byte == HIL_HEAD_1) ? 1 : 0;
        return false;
    }

    // 保存当前字节
    rx_frame[rx_index] = byte;
    rx_index++;

    // 尚未收到完整数据帧
    if (rx_index < HIL_COMMAND_FRAME_SIZE)
    {
        return false;
    }

    // 提取收到的CRC
    uint16_t received_crc =
        (uint16_t)rx_frame[13] |
        ((uint16_t)rx_frame[14] << 8);

    // 计算本地CRC
    uint16_t calculated_crc =
        HIL_CRC16(&rx_frame[2], 11);

    // 检查类型、长度以及CRC
    if (rx_frame[3] == HIL_TYPE_COMMAND &&
        rx_frame[4] == 8 &&
        received_crc == calculated_crc)
    {
        command->seq = rx_frame[2];

        command->target_left =
            ReadInt16(&rx_frame[5]);

        command->target_right =
            ReadInt16(&rx_frame[7]);

        command->feedback_left =
            ReadInt16(&rx_frame[9]);

        command->feedback_right =
            ReadInt16(&rx_frame[11]);

        rx_index = 0;

        return true;
    }

    // 数据帧错误，尝试重新寻找帧头
    for (uint8_t i = 1;
         i < HIL_COMMAND_FRAME_SIZE - 1;
         i++)
    {
        if (rx_frame[i] == HIL_HEAD_1 &&
            rx_frame[i + 1] == HIL_HEAD_2)
        {
            rx_index = HIL_COMMAND_FRAME_SIZE - i;

            memmove(rx_frame,
                    &rx_frame[i],
                    rx_index);

            return false;
        }
    }

    // 保留可能属于下一帧的第一个帧头
    if (rx_frame[14] == HIL_HEAD_1)
    {
        rx_frame[0] = HIL_HEAD_1;
        rx_index = 1;
    }
    else
    {
        rx_index = 0;
    }

    return false;
}


// 5. 构建STM32状态反馈帧

void HIL_BuildStatus(const HIL_Status *status,
                     uint8_t *frame)
{
    frame[0] = HIL_HEAD_1;
    frame[1] = HIL_HEAD_2;

    frame[2] = status->seq;

    frame[3] = HIL_TYPE_STATUS;

    frame[4] = 5;

    WriteInt16(&frame[5], status->pwm_left);
    WriteInt16(&frame[7], status->pwm_right);

    frame[9] = status->active;

    uint16_t crc = HIL_CRC16(&frame[2], 8);

    frame[10] = (uint8_t)(crc & 0xFF);
    frame[11] = (uint8_t)(crc >> 8);
}
