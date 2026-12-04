"""
Inverse kinematics for an n-link arm using the Jacobian inverse method

Author: Daniel Ingram (daniel-s-ingram)
        Atsushi Sakai (@Atsushi_twi)
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
from ArmNavigation.n_joint_arm_to_point_control.NLinkArm import NLinkArm
from utils.angle import angle_mod

# Simulation parameters
Kp = 2
dt = 0.1
N_LINKS = 3
N_ITERATIONS = 10000

# States
WAIT_FOR_NEW_GOAL = 1
MOVING_TO_GOAL = 2

show_animation = True


def main(Random):  # pragma: no cover
    """
    Creates an arm using the NLinkArm class and uses its inverse kinematics
    to move it to the desired position.
    """
    #Inicializamos el brazo con 3 articulaciones, todas con angulo 0 y longitud 2, y la meta en x=todos tumbados, y=0
    link_lengths = [2] * N_LINKS
    joint_angles = np.array([0] * N_LINKS)
    if Random:
        i_goal = 0
        goal_pos = get_random_goal(link_lengths)
    else:
        goal_pos = [N_LINKS, 0]
        i_goal = 0  
    arm = NLinkArm(link_lengths, joint_angles, goal_pos, show_animation)
    state = WAIT_FOR_NEW_GOAL
    solution_found = False

    while True:
        old_goal = np.array(goal_pos)
        goal_pos = np.array(arm.goal)
        end_effector = arm.end_effector
        errors, distance = distance_to_goal(end_effector, goal_pos)

        # State machine to allow changing of goal before current goal has been reached
        if state is WAIT_FOR_NEW_GOAL:
            if distance > 0.1 and not solution_found:
                joint_goal_angles, solution_found = inverse_kinematics(
                    link_lengths, joint_angles, goal_pos)
                if not solution_found:
                    print("Solution could not be found.")
                    state = WAIT_FOR_NEW_GOAL
                    arm.goal = end_effector
                elif solution_found:
                    state = MOVING_TO_GOAL
        elif state is MOVING_TO_GOAL:
            if distance > 0.1 and all(old_goal == goal_pos):
                joint_angles = joint_angles + Kp * \
                    ang_diff(joint_goal_angles, joint_angles) * dt
            else:
                state = WAIT_FOR_NEW_GOAL
                solution_found = False
                if Random:
                    arm.goal = get_random_goal(link_lengths)
                    i_goal += 1
        if i_goal >= 10:
            break

        arm.update_joints(joint_angles)

#Va moviendo poco a poco las articulaciones hasta que la punta final se acerque a la meta, y cuando lo hace
def inverse_kinematics(link_lengths, joint_angles, goal_pos):
    """
    Calculates the inverse kinematics using the Jacobian inverse method.
    """
    for iteration in range(N_ITERATIONS):
        current_pos = forward_kinematics(link_lengths, joint_angles)
        errors, distance = distance_to_goal(current_pos, goal_pos)
        if distance < 0.1: #Si esta cerca de la meta, termina y devuelve los angulos de las articulaciones y TRUE
            print("Solution found in %d iterations." % iteration)
            return joint_angles, True
        J = jacobian_inverse(link_lengths, joint_angles) #Sacamos la inversa de la matriz jacobiana
        joint_angles = joint_angles + np.matmul(J, errors) #Sabiendo cuanto falta en x e y, calculamos cuanto hay que girar cada articulación para acercarse a la meta
    return joint_angles, False #Si no se ha acercado a la meta, devuelve los angulos de las articulaciones y FALSE

def get_random_goal(link_lengths):
    from random import random
    SAREA = 2.0 * sum(link_lengths)*0.95
    n1 = random()
    n2 = random()
    return [SAREA * n1- SAREA / 2.0,
            SAREA * n2 - SAREA / 2.0]

#Sabiendo los angulos y las longitudes de los eslabones, calcula la posición de la punta final
def forward_kinematics(link_lengths, joint_angles):
    x = y = 0
    for i in range(1, N_LINKS + 1):
        x += link_lengths[i - 1] * np.cos(np.sum(joint_angles[:i]))
        y += link_lengths[i - 1] * np.sin(np.sum(joint_angles[:i]))
    return np.array([x, y]).T

#Saca la inversa de la matriz jacobiana, los giros de cada articulación necesarios para mover la punta final1 unidad en x y en y (N x 2)
def jacobian_inverse(link_lengths, joint_angles):
    J = np.zeros((2, N_LINKS))
    for i in range(N_LINKS):
        for j in range(i, N_LINKS):
            J[0, i] -= link_lengths[j] * np.sin(np.sum(joint_angles[:j]))
            J[1, i] += link_lengths[j] * np.cos(np.sum(joint_angles[:j]))

    return np.linalg.pinv(J)

def distance_to_goal(current_pos, goal_pos):
    x_diff = goal_pos[0] - current_pos[0]
    y_diff = goal_pos[1] - current_pos[1]
    return np.array([x_diff, y_diff]).T, np.hypot(x_diff, y_diff)

def ang_diff(theta1, theta2):
    """
    Returns the difference between two angles in the range -pi to +pi
    """
    return angle_mod(theta1 - theta2)

if __name__ == '__main__':
    Random = True
    main(Random)
