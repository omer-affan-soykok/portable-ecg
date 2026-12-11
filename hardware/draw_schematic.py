"""Render an explicit module-level circuit schematic, not an EDA simulation."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

fig, ax = plt.subplots(figsize=(20, 13))
ax.set(xlim=(0, 20), ylim=(0, 13)); ax.axis('off')
wire_color = '#14613b'

def line(x1,y1,x2,y2,color=wire_color,lw=1.6):
    ax.plot([x1,x2],[y1,y2],c=color,lw=lw)

def text(x,y,s,size=10,ha='left',va='center',**kwargs):
    ax.text(x,y,s,fontsize=size,ha=ha,va=va,family='DejaVu Sans',**kwargs)

def ground(x,y):
    line(x,y,x,y-.15)
    for width,drop in [(.32,.15),(.21,.22),(.1,.29)]:
        line(x-width/2,y-drop,x+width/2,y-drop,color='black',lw=1.2)

def cap(x,top,bottom,name,value):
    mid=(top+bottom)/2
    line(x,top,x,mid+.06);line(x,mid-.06,x,bottom)
    line(x-.15,mid+.06,x+.15,mid+.06,color='black')
    line(x-.15,mid-.06,x+.15,mid-.06,color='black')
    text(x+.22,mid,f'{name}\n{value}',9)

def resistor_h(x1,x2,y,name):
    mid=(x1+x2)/2
    line(x1,y,mid-.3,y);line(mid+.3,y,x2,y)
    ax.add_patch(Rectangle((mid-.3,y-.11),.6,.22,fill=False,ec='black',lw=1.4))
    text(mid,y+.35,name,10,ha='center')

def resistor_v(x,top,bottom,name):
    mid=(top+bottom)/2
    line(x,top,x,mid+.3);line(x,mid-.3,x,bottom)
    ax.add_patch(Rectangle((x-.11,mid-.3),.22,.6,fill=False,ec='black',lw=1.4))
    text(x+.2,mid,name,10)

def dot(x,y):
    ax.add_patch(Circle((x,y),.045,color=wire_color))

def module(x,y,w,h,title,pins):
    ax.add_patch(Rectangle((x,y),w,h,facecolor='#fffbea',edgecolor='black',lw=1.5))
    text(x+w/2,y+h+.35,title,11,ha='center',weight='bold')
    for py,pin,net in pins:
        line(x-.6,py,x,py)
        text(x+.1,py,pin,10)
        if net=='GND':
            ground(x-.6,py)
        else:
            text(x-.7,py,net,10,ha='right',color='#123c83')

ax.add_patch(Rectangle((.2,.2),19.6,12.6,fill=False,ec='black'))
text(10,12.45,'PORTABLE ECG — MODULE-LEVEL CIRCUIT SCHEMATIC',19,ha='center',weight='bold')
text(10,12.02,'REV A | Assumed boards | Engineering review draft — not patient-safety validated',11,ha='center')
# Battery, switch, reverse-polarity diode, and regulator.
text(.65,11.7,'BATTERY POWER SUPPLY',11,weight='bold')
line(1.4,10.8,2.5,10.8)
for i in range(3):
    yy=10.5-i*.25
    line(1.23,yy,1.57,yy,color='black')
    line(1.3,yy-.1,1.5,yy-.1,color='black')
line(1.4,10.8,1.4,10.5);line(1.4,9.9,1.4,9.55);ground(1.4,9.55)
text(2.1,9.75,'BT1\n3 × AA alkaline\n4.5 V nominal',9,ha='left')
ax.add_patch(Circle((2.5,10.8),.045,fill=False));ax.add_patch(Circle((3,10.8),.045,fill=False))
line(2.5,10.8,2.94,11.02,color='black');text(2.75,11.3,'S1 SPST',10,ha='center')
line(3,10.8,3.8,10.8)
ax.add_patch(Polygon([[3.8,10.66],[3.8,10.94],[4.06,10.8]],closed=True,fill=False,ec='black'))
line(4.08,10.64,4.08,10.96,color='black');line(4.08,10.8,6.1,10.8)
text(4,11.3,'D1 SS14',10,ha='center')
text(5.2,11.05,'REG_IN',9,ha='center')
cap(5.2,10.8,9.8,'C1','10 µF\n10 V');dot(5.2,10.8);ground(5.2,9.8)
ax.add_patch(Rectangle((6.1,10.2),3,1.1,facecolor='#fffbea',ec='black'))
text(7.6,11.55,'U3 Pololu S13V10F5',11,ha='center',weight='bold')
text(6.25,10.8,'VIN');text(8.95,10.8,'VOUT',ha='right');text(7.6,10.35,'GND',ha='center')
line(7.6,10.2,7.6,9.8);ground(7.6,9.8)
line(9.1,10.8,11.7,10.8);text(11.8,10.8,'+5V_BAT',11,color='#123c83')
cap(10.3,10.8,9.8,'C2','47 µF / 10 V\nelectrolytic');dot(10.3,10.8);ground(10.3,9.8)
text(10.05,10.62,'+',10)
text(14,10.9,'ONE SUPPLY ONLY\nNo USB / charger / wired instruments\nwhile electrodes are attached.',11,color='#a21c1c')
# Named nets are electrical connections, not routing guesses.
module(3.9,4.25,3.45,4.4,'U1  ESP32-DevKitC V4\nESP32-WROOM-32 family',[
(8.25,'J2.19   5V','+5V_BAT'),(7.75,'J2.14   GND','GND'),
(7.15,'J2.1     3V3','+3V3'),(6.55,'J2.5     GPIO34','ECG_ADC'),
(5.95,'J2.9     GPIO25','LEAD_OFF_PLUS'),(5.35,'J2.10   GPIO26','LEAD_OFF_MINUS')])
text(5.6,4.65,'GPIO34 = ADC1_CH6\nOther header pins omitted\nUSB NOT CONNECTED',9,ha='center')
module(11,4.25,3.25,4.4,'U2  SparkFun AD8232\nSEN-12650 breakout',[
(8.25,'3.3V','+3V3'),(7.85,'GND','GND'),(7.45,'SDN','+3V3'),
(7.05,'OUTPUT','ECG_OUT'),(6.65,'LO+','LEAD_OFF_PLUS'),(6.25,'LO−','LEAD_OFF_MINUS'),
(5.85,'RA','ELECTRODE_RA'),(5.45,'LA','ELECTRODE_LA'),(5.05,'RL','ELECTRODE_RL')])
text(12.6,4.55,'Onboard ECG circuit retained',8,ha='center')
# Independent bypass circuit. Bottom rail is GND, never SDN.
text(16.8,8.6,'U2 SUPPLY BYPASS',10,ha='center',weight='bold')
line(15.5,8.1,17.8,8.1);text(16.65,8.35,'+3V3',10,ha='center',color='#123c83')
cap(15.5,8.1,7.1,'C3','100 nF');cap(17.8,8.1,7.1,'C4','10 µF')
line(15.5,7.1,17.8,7.1);ground(16.65,7.1)
# Logical connector symbol.
text(16.8,6.55,'J1 ELECTRODE CABLE',10,ha='center',weight='bold')
ax.add_patch(Rectangle((15.1,4.75),.5,1.4,fill=False,ec='black'))
for yy,pin,name in [(5.9,1,'ELECTRODE_RA'),(5.45,2,'ELECTRODE_LA'),(5,3,'ELECTRODE_RL')]:
    ax.add_patch(Circle((15.35,yy),.07,fill=False,ec='black'))
    line(15.6,yy,16,yy);text(15,yy,str(pin),9,ha='right');text(16.1,yy,name,10,color='#123c83')
text(17,4.4,'Logical labels: verify cable contacts.\nRL is NOT circuit ground.',9,ha='center')
# ADC divider, with explicit split node and two shunt components.
text(.65,3.85,'ADC DIVIDER / BYPASS',10,weight='bold')
text(1.1,3.25,'ECG_OUT',10,color='#123c83');line(2.2,3.25,2.6,3.25)
resistor_h(2.6,4.5,3.25,'R1 10 kΩ 1%')
line(4.5,3.25,7.6,3.25);text(7.75,3.25,'ECG_ADC',10,color='#123c83')
resistor_v(5,3.25,1.95,'R2\n10 kΩ 1%');cap(7,3.25,1.95,'C5','100 nF')
for x in [5,7]: dot(x,3.25);ground(x,1.95)
text(10.1,3.25,'V_ADC ≈ V_OUTPUT / 2\nRC corner ≈ 318 Hz (not a complete anti-alias filter).\nConfigure attenuation and calibrate; verify on bench.',10)
text(.65,1.35,'Matching net names are connected. GND is battery-side reference, not earth. ADC output bias/gain require calibration.',10)
text(.65,.92,'Supervised human-connected use: BATTERY + WIRELESS ONLY. No USB, charging, mains or wired instruments.',10,color='#a21c1c',weight='bold')
text(.65,.5,'Module schematic only; no Proteus simulation performed. Values and power/noise response require review.',9)
text(19.3,.5,'2026-10-22 | Rev A',9,ha='right')
folder=Path(__file__).resolve().parent
for extension in ['svg','pdf','png']:
    path=folder/f'circuit_rev_a.{extension}'
    fig.savefig(path,dpi=200,bbox_inches='tight',facecolor='white')
    print(path)
plt.close(fig)
