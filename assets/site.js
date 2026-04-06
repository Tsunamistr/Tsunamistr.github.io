(function () {
  var mail = document.querySelector('[data-mail]');
  if (mail) {
    mail.addEventListener('click', function () {
      var addr = mail.getAttribute('data-mail');
      var label = mail.querySelector('[data-mail-label]');
      if (label) label.textContent = addr;
      window.location.href = 'mailto:' + addr;
    });
  }

  var filter = document.getElementById('note-filter');
  if (filter) {
    var items = Array.prototype.slice.call(document.querySelectorAll('.idx-item'));
    var groups = Array.prototype.slice.call(document.querySelectorAll('.idx-group'));
    var counter = document.querySelector('[data-filter-count]');
    var total = items.length;

    var apply = function () {
      var q = filter.value.trim().toLowerCase();
      var shown = 0;
      items.forEach(function (item) {
        var text = (item.getAttribute('data-title') || '') + ' ' + item.textContent;
        var hit = !q || text.toLowerCase().indexOf(q) !== -1;
        item.classList.toggle('is-hidden', !hit);
        if (hit) shown += 1;
      });
      groups.forEach(function (group) {
        var any = group.querySelectorAll('.idx-item:not(.is-hidden)').length > 0;
        group.classList.toggle('is-empty', !any);
      });
      if (counter) counter.textContent = q ? shown + ' / ' + total + ' 篇' : total + ' 篇';
    };

    filter.addEventListener('input', apply);
  }
})();
