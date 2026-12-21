"""Public-world facts for the one-step negative control. Only the cue goes into the prompt."""

# Airport names resolve ambiguities in cities with multiple airports.
AIRPORTS = """
Atlanta Hartsfield-Jackson|ATL
Beijing Capital|PEK
Beijing Daxing|PKX
London Heathrow|LHR
London Gatwick|LGW
Paris Charles de Gaulle|CDG
Paris Orly|ORY
Amsterdam Schiphol|AMS
Tokyo Haneda|HND
Tokyo Narita|NRT
Seoul Incheon|ICN
Singapore Changi|SIN
Hong Kong International|HKG
Shanghai Pudong|PVG
Shanghai Hongqiao|SHA
Frankfurt am Main|FRA
Munich Franz Josef Strauss|MUC
Madrid Barajas|MAD
Barcelona El Prat|BCN
Rome Fiumicino|FCO
Milan Malpensa|MXP
Vienna Schwechat|VIE
Zurich Airport|ZRH
Geneva Cointrin|GVA
Sydney Kingsford Smith|SYD
Melbourne Tullamarine|MEL
Auckland Airport|AKL
Los Angeles International|LAX
San Francisco International|SFO
New York John F. Kennedy International|JFK
New York LaGuardia|LGA
Chicago O'Hare|ORD
Denver International|DEN
Dallas Fort Worth International|DFW
Seattle Tacoma International|SEA
Boston Logan International|BOS
Miami International|MIA
Toronto Pearson|YYZ
Vancouver International|YVR
Montreal Trudeau|YUL
Mexico City Benito Juarez|MEX
Dubai International|DXB
Doha Hamad International|DOH
Abu Dhabi Zayed International|AUH
Bangkok Suvarnabhumi|BKK
Kuala Lumpur International|KUL
Jakarta Soekarno Hatta|CGK
Manila Ninoy Aquino|MNL
Delhi Indira Gandhi International|DEL
Mumbai Chhatrapati Shivaji Maharaj International|BOM
Copenhagen Kastrup|CPH
Oslo Gardermoen|OSL
Stockholm Arlanda|ARN
Helsinki Vantaa|HEL
Reykjavik Keflavik|KEF
Brussels Airport|BRU
"""
CURRENCIES = """
Japan|JPY
United Kingdom|GBP
Switzerland|CHF
China|CNY
Australia|AUD
Canada|CAD
United States|USD
South Korea|KRW
India|INR
Brazil|BRL
Mexico|MXN
South Africa|ZAR
Singapore|SGD
New Zealand|NZD
Norway|NOK
Sweden|SEK
Denmark|DKK
Poland|PLN
Czech Republic|CZK
Hungary|HUF
Romania|RON
Iceland|ISK
Turkey|TRY
Israel|ILS
Saudi Arabia|SAR
United Arab Emirates|AED
Qatar|QAR
Kuwait|KWD
Bahrain|BHD
Oman|OMR
Jordan|JOD
Egypt|EGP
Morocco|MAD
Kenya|KES
Tanzania|TZS
Uganda|UGX
Nigeria|NGN
Ghana|GHS
Ethiopia|ETB
Thailand|THB
Vietnam|VND
Malaysia|MYR
Indonesia|IDR
Philippines|PHP
Pakistan|PKR
Bangladesh|BDT
Sri Lanka|LKR
Nepal|NPR
Kazakhstan|KZT
Georgia|GEL
Armenia|AMD
Azerbaijan|AZN
Albania|ALL
Serbia|RSD
Uruguay|UYU
Chile|CLP
"""
ELEMENTS = """
Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium
Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese
Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium Strontium
Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin
Antimony Tellurium Iodine Xenon Caesium Barium
"""
PORTS = """
FTP control TCP|21
SSH TCP|22
Telnet TCP|23
SMTP relay TCP|25
DNS UDP|53
HTTP TCP|80
HTTPS TCP|443
POP3 TCP|110
IMAP TCP|143
NTP UDP|123
TFTP UDP|69
DHCPv4 server UDP|67
DHCPv4 client UDP|68
SNMP requests UDP|161
SNMP traps UDP|162
LDAP TCP|389
LDAP over TLS TCP|636
POP3 over TLS TCP|995
IMAP over TLS TCP|993
SMTP message submission TCP (STARTTLS)|587
NNTP TCP|119
NNTP over TLS TCP|563
BGP TCP|179
RIP v2 UDP|520
RIPng UDP|521
Kerberos KDC UDP|88
RTSP TCP|554
SIP UDP|5060
SIP over TLS TCP|5061
MQTT TCP|1883
MQTT over TLS TCP|8883
CoAP UDP|5683
CoAP over DTLS UDP|5684
AMQP TCP|5672
AMQP over TLS TCP|5671
PostgreSQL TCP|5432
MySQL classic protocol TCP|3306
Microsoft SQL Server default instance TCP|1433
RDP TCP|3389
SMB direct TCP|445
NetBIOS name service UDP|137
NetBIOS datagram service UDP|138
NetBIOS session service TCP|139
Syslog UDP|514
Syslog over TLS TCP|6514
rsync daemon TCP|873
IPP TCP|631
Diameter TCP|3868
NFS TCP|2049
ONC RPC portmapper UDP|111
Gopher TCP|70
WHOIS TCP|43
Finger TCP|79
IRC over TLS TCP|6697
Redis default TCP|6379
Memcached default TCP|11211
"""


def pairs(table):
    return [line.split("|") for line in table.strip().splitlines()]


CATALOG = {
    "airport": pairs(AIRPORTS),
    "currency": pairs(CURRENCIES),
    "element": [(name, i) for i, name in enumerate(ELEMENTS.split(), 1)],
    "port": [(name, int(port)) for name, port in pairs(PORTS)],
}
QUESTIONS = {
    "airport": "three-letter IATA airport code",
    "currency": "ISO 4217 alphabetic code of the national currency",
    "element": "atomic number",
    "port": "standard/default port number",
}
ANSWERS = {kind: dict(facts) for kind, facts in CATALOG.items()}
