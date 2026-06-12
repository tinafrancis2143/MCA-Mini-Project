"""
URL configuration for stego_project project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
from django.contrib.auth import views as auth_views
# FIX: Import the whole views file so we can access signup and landing
from web_app import views 

urlpatterns = [
    path('admin/', admin.site.urls),

    # Authentication Paths
    path('login/', auth_views.LoginView.as_view(template_name='login.html'), name='login'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('signup/', views.signup, name='signup'), # Points to the function in views.py

    # Navigation Paths
    path('', views.landing, name='landing'),      # NEW: The Start/Landing Page
    path('dashboard/', views.home, name='home'),  # Dashboard moved to /dashboard/
    path('hide/', views.hide_content, name='hide'),
    path('extract/', views.extract_content, name='extract'),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)