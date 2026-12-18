document.addEventListener('DOMContentLoaded', function() {
    'use strict';

    var tooltips = document.querySelectorAll('[data-bs-toggle="tooltip"]');
    tooltips.forEach(function(tooltip) {
        new bootstrap.Tooltip(tooltip);
    });

    var mobileOffcanvas = document.getElementById('dashboardSidebarMobile');
    if (mobileOffcanvas) {
        mobileOffcanvas.addEventListener('hidden.bs.offcanvas', function () {
            document.body.style.overflow = '';
        });
        mobileOffcanvas.addEventListener('show.bs.offcanvas', function () {
            document.body.style.overflow = 'hidden';
        });
    }
});
