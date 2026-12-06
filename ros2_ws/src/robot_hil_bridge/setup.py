from setuptools import setup

setup(
    name='robot_hil_bridge',
    version='0.1.0',
    packages=['robot_hil_bridge'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/robot_hil_bridge']),
        ('share/robot_hil_bridge', ['package.xml']),
        ('share/robot_hil_bridge/launch', ['launch/hil_single_wheel.launch.py', 'launch/hil_dual_wheel.launch.py']),
        ('share/robot_hil_bridge/config', ['config/virtual_motor.yaml', 'config/left_effort.yaml', 'config/dual_effort.yaml']),
    ],
    install_requires=['setuptools', 'pyserial', 'PyYAML'],
    tests_require=['pytest'],
    maintainer='loyce_karina',
    maintainer_email='loyce_karina@todo.todo',
    description='Serial link validation for the STM32 hardware-in-the-loop bridge.',
    license='TODO',
    entry_points={'console_scripts': [
        'effort_watchdog = robot_hil_bridge.effort_watchdog:main',
        'dual_wheel = robot_hil_bridge.dual_wheel:main',
        'single_wheel = robot_hil_bridge.single_wheel:main',
        'serial_probe = robot_hil_bridge.serial_probe:main',
    ]},
)
