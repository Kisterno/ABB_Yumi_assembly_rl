"""Environnement d'entraînement du robot.

Chaîne de traitement d'un ordre de l'agent :
arm_order.py reçoit les déplacements relatifs, rotations axe-angle et ouvertures des deux pinces.
posture.py calcule les angles du bras qui placent ce centre.
trajectory.py calcule la courbe des angles envoyés aux moteurs, assembly.py assemble le tout.
"""
