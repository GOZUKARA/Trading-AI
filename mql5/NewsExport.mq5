//+------------------------------------------------------------------+
//| NewsExport.mq5 - MT5 ekonomik takvimini CSV'ye yazar.            |
//| Kullanim: MetaEditor'da derle, grafige surukle (Script).         |
//| Cikti: <Terminal>\Common\Files\xau_news.csv  (sunucu saati)      |
//+------------------------------------------------------------------+
#property script_show_inputs
#property strict

input datetime InpFrom          = D'2020.01.01 00:00'; // Baslangic
input int      InpDaysAhead     = 120;                 // Kac gun ileriye
input string   InpCurrencies    = "USD";               // Virgullu liste: USD,EUR
input int      InpMinImportance = 2;                   // 1 dusuk, 2 orta, 3 yuksek
input string   InpFile          = "xau_news.csv";

string Clean(string s)
{
   StringReplace(s, ",", ";");
   StringReplace(s, "\"", "'");
   StringReplace(s, "\r", " ");
   StringReplace(s, "\n", " ");
   return s;
}

void OnStart()
{
   datetime to = TimeTradeServer() + (datetime)(InpDaysAhead * 86400);
   string cur[];
   int nc = StringSplit(InpCurrencies, ',', cur);
   if(nc <= 0) { Print("Para birimi listesi bos"); return; }

   int h = FileOpen(InpFile, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(h == INVALID_HANDLE) { Print("Dosya acilamadi: ", GetLastError()); return; }

   FileWriteString(h, "#range," + TimeToString(InpFrom, TIME_DATE | TIME_MINUTES) + "," +
                      TimeToString(to, TIME_DATE | TIME_MINUTES) + "\n");
   FileWriteString(h, "time,currency,importance,event\n");

   int total = 0;
   for(int c = 0; c < nc; c++)
   {
      string ccy = cur[c];
      StringTrimLeft(ccy); StringTrimRight(ccy);
      MqlCalendarValue values[];
      if(!CalendarValueHistory(values, InpFrom, to, NULL, ccy))
      {
         Print("Takvim alinamadi (", ccy, "), hata: ", GetLastError());
         continue;
      }
      for(int i = 0; i < ArraySize(values); i++)
      {
         MqlCalendarEvent ev;
         if(!CalendarEventById(values[i].event_id, ev)) continue;
         if((int)ev.importance < InpMinImportance) continue;
         FileWriteString(h, TimeToString(values[i].time, TIME_DATE | TIME_MINUTES) + "," +
                            ccy + "," + IntegerToString((int)ev.importance) + "," +
                            Clean(ev.name) + "\n");
         total++;
      }
   }
   FileClose(h);
   PrintFormat("Haber disa aktarim bitti: %d satir -> %s (Common\\Files)", total, InpFile);
}
