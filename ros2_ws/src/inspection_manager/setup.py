from setuptools import setup

package_name = 'inspection_manager'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/patrol_waypoints.yaml']),
        ('share/' + package_name + '/launch', ['launch/patrol_manager.launch.py']),
    ],
    install_requires=['setuptools', 'PyYAML'],
    tests_require=['pytest'],
    zip_safe=True,
    maintainer='loyce_karina',
    maintainer_email='loyce_karina@todo.todo',
    description='Sequential inspection missions using the Nav2 NavigateToPose action.',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'patrol_manager = inspection_manager.patrol_manager:main',
    ]},
)
