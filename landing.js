// Cached versions of the landing page still load this file.
const heroChat = document.querySelector('.chat-jump');
if (heroChat) heroChat.href = './chat-bot/?v=10';
for (const card of document.querySelectorAll('.persona-card')) {
  const destination = new URL('./chat-bot/', document.baseURI);
  destination.search = new URL(card.href).search;
  destination.searchParams.set('v', '10');
  card.href = destination.href;
  card.removeAttribute('target');
}
document.querySelector('.book-feature figcaption')?.remove();
