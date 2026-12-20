"""Perception 6D et détection d'obstacles pour le YuMi.

Intègre la calibration par mire ChArUco, la détection 2D par YOLO26-Pose,
le calcul de pose 6D (SQPnP puis recalage ICP sur la profondeur), la détection
d'obstacles et la boucle complète exécutée à 10 Hz.
"""
