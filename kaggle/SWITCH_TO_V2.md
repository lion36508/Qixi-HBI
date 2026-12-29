# kaggle_cell_v2 par switch kaise karein / Switching to v2

## Same Kaggle session (sabse aasaan, checkpoint dobara upload nahi hoga)
1. Kaggle mein chal rahe cell ko interrupt (stop button) karo. Training background mein chalti rahegi.
2. Naye cell mein `ctl('stop')` chalao. Thodi der baad `ctl('status')` mein state "stopped" aana chahiye. Purana checkpoint Kaggle session mein hi rehta hai.
3. (Optional backup) Colab mein "saved:" aane ka intezaar karo. Uske baad Colab cell khud ruk jaata hai.
4. Naye cell mein kaggle_cell_v2.py paste karke chalao (WAIT = 1 default hai). Yeh purane trainer ko hata kar wahi URL, token aur local checkpoint use karta hai.
5. Colab mein wahi URL/token ke saath colab_cell dobara chalao. Isse training resume ho jaayegi. Colab ke bina shuru karna ho to Kaggle mein `ctl('start')`.

## Naya Kaggle session
1. Agar purana session zinda hai to pehle upar ke steps 1-3 karo aur Drive par checkpoint confirm karo.
2. Naye session mein GPU T4 x2 + Internet on, phir kaggle_cell_v2.py (WAIT = 1).
3. Naya URL aur token Colab cell mein daal kar chalao. Colab Drive ka checkpoint bhejega aur training wahin se chalegi.
   Agar Drive par checkpoint nahi hai, to yeh step 0 se shuru karega.

## Check
- Log mein "fast=1" aur "start at step N (resumed)" hona chahiye.
- Ab har step line mein asli s/step aur collect / batch / train ka time aata hai.
- Fast path mein error aaye to `ctl('stop')`, phir `FAST = 0` karke dobara chalao.
