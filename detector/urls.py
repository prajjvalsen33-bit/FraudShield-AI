from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("analyze/", views.analyze_message, name="analyze"),
    path("history/", views.detection_history, name="history"),
]